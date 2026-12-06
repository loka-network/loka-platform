"""The memory layer's HTTP surface, mounted on the twin.

The calls are the memory package's; this file only translates them to HTTP. When memory becomes
its own service, this file moves with it and the twin calls these routes instead of the package.

    GET   /v1/twins/{id}/recall?q=&audience=&trust=   what comes to mind (and the trace)
    GET   /v1/twins/{id}/scene?q=                     for another agent: profile + recall
    GET   /v1/twins/{id}/sea                          nodes, edges, regions, stats
    GET   /v1/twins/{id}/sea/nodes/{node}             one node: evidence, links, history
    PATCH /v1/twins/{id}/sea/nodes/{node}             the owner's hand: right / wrong / edit /
                                                      delete / seal / unseal / confirm /
                                                      drop / prioritize
    GET   /v1/twins/{id}/sea/frontier                 what it knows it does not know
    POST  /v1/twins/{id}/sea/frontier                 "go and learn this"
    GET   /v1/twins/{id}/sea/snapshots                the growth replay
    GET   /v1/twins/{id}/sea/traces                   recent recalls, for the live view
    GET   /v1/twins/{id}/runtime                      what it is doing right now
    POST  /v1/twins/{id}/sea/consolidate              run the night now (for testing, demos)
    GET   /v1/twins/{id}/sea/rehearsals               predictions, open and settled, and the score
    POST  /v1/twins/{id}/sea/rehearse                 rehearse now (demos; normally the heartbeat)
    POST  /v1/twins/{id}/sea/rehearsals/{rehearsal}   {"correct": true|false, "outcome": "..."}
    GET   /v1/twins/{id}/sea/types                    drafted new kinds, and the ones adopted
    POST  /v1/twins/{id}/sea/types/discover           look for a new kind now (demos)
    POST  /v1/twins/{id}/sea/types/{proposal}         {"action": "accept" | "reject"}
    POST  /v1/twins/{id}/sea/relearn                  learn everything kept again, in the
                                                      background, with today's extractor
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException, Response
from loka_memory import Memory, NotFound, Refused
from pydantic import BaseModel, Field, StringConstraints

ACTIONS = ("right", "wrong", "edit", "delete", "seal", "unseal", "confirm", "drop",
           "prioritize")


class Correction(BaseModel):
    action: str
    label: str | None = Field(default=None, max_length=60)
    summary: str | None = Field(default=None, max_length=400)


class Outcome(BaseModel):
    correct: bool
    outcome: str = Field(default="", max_length=200)


class RehearsalScenario(BaseModel):
    situation: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=2, max_length=500)
    ]
    language: Literal["zh", "en"] = "zh"


class DecisionFeedback(BaseModel):
    feedback_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    choice: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, max_length=600)] = ""
    confirmed: Literal[True]


class PriceReplayFeedback(BaseModel):
    feedback_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    language: Literal["zh", "en"] = "zh"
    point: Literal[0, 1, 2]
    reason: Annotated[str, StringConstraints(strip_whitespace=True, max_length=600)] = ""
    confirmed: Literal[True]


class TypeDecision(BaseModel):
    action: str


class Learn(BaseModel):
    topic: str = Field(min_length=1, max_length=60)


class StimulusItem(BaseModel):
    stimulus: str = Field(default="external_change", min_length=1, max_length=40)
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=240)]
    basis_nodes: list[str] = Field(default_factory=list)
    urgency: float = Field(default=0.5, ge=0.0, le=1.0)
    value: float = Field(default=0.6, ge=0.0, le=1.0)
    care: float = Field(default=0.3, ge=0.0, le=1.0)
    ttl_hours: float = Field(default=24.0, gt=0.0, le=720.0)
    dedup_key: str | None = Field(default=None, max_length=120)


class StimulusBatch(BaseModel):
    events: list[StimulusItem] = Field(default_factory=list)
    user_busy: bool = False
    commit_reach: bool = True


class ThoughtFeedbackBody(BaseModel):
    reaction: Literal["engaged", "helpful", "ignored", "dismissed", "mute_topic"]


def router(memory: Memory, twin_or_404: Callable[[str], dict[str, Any]]) -> APIRouter:
    r = APIRouter(tags=["sea"])

    @r.get("/v1/twins/{twin_id}/recall")
    def recall(twin_id: str, q: str, audience: str = "owner",
               trust: float = 1.0) -> dict[str, Any]:
        twin_or_404(twin_id)
        return memory.recall(twin_id, q, audience=audience, trust=trust)

    @r.get("/v1/twins/{twin_id}/scene")
    def scene(twin_id: str, q: str, audience: str = "owner",
              trust: float = 1.0) -> dict[str, Any]:
        twin_or_404(twin_id)
        return memory.scene(twin_id, q, audience=audience, trust=trust)

    @r.get("/v1/twins/{twin_id}/sea")
    def sea(twin_id: str, archived: bool = False) -> dict[str, Any]:
        twin_or_404(twin_id)
        return memory.sea(twin_id, include_archived=archived)

    @r.get("/v1/twins/{twin_id}/sea/nodes/{node_id}")
    def node(twin_id: str, node_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        try:
            return memory.node(twin_id, node_id)
        except NotFound:
            raise HTTPException(404, "no such node") from None

    @r.patch("/v1/twins/{twin_id}/sea/nodes/{node_id}")
    def correct(twin_id: str, node_id: str, body: Correction) -> dict[str, Any]:
        twin_or_404(twin_id)
        if body.action not in ACTIONS:
            raise HTTPException(422, f"action must be one of {', '.join(ACTIONS)}")
        try:
            out = memory.correct(twin_id, node_id, body.action, label=body.label,
                                 summary=body.summary)
        except NotFound:
            raise HTTPException(404, "no such node") from None
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None
        return {"node": out, "deleted": out is None}

    @r.get("/v1/twins/{twin_id}/sea/frontier")
    def frontier(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, "gaps": memory.frontier(twin_id)}

    @r.post("/v1/twins/{twin_id}/sea/frontier", status_code=201)
    def learn(twin_id: str, body: Learn) -> dict[str, Any]:
        twin_or_404(twin_id)
        gap = memory.ask_to_study(twin_id, body.topic.strip())
        return {"twin_id": twin_id, "gap": {"node_id": gap["node_id"], "label": gap["label"],
                                            "state": gap["state"]}}

    @r.get("/v1/twins/{twin_id}/sea/snapshots")
    def snapshots(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, "snapshots": memory.snapshots(twin_id)}

    @r.get("/v1/twins/{twin_id}/sea/traces")
    def traces(twin_id: str, limit: int = 20) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, "traces": memory.traces(twin_id, min(limit, 100))}

    @r.get("/v1/twins/{twin_id}/runtime")
    def runtime(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.status(twin_id)}

    @r.post("/v1/twins/{twin_id}/sea/consolidate")
    def consolidate(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return memory.consolidate(twin_id)

    @r.get("/v1/twins/{twin_id}/sea/rehearsals")
    def rehearsals(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.rehearsals(twin_id)}

    @r.post("/v1/twins/{twin_id}/sea/rehearse")
    def rehearse(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.rehearse(twin_id)}

    @r.post("/v1/twins/{twin_id}/sea/rehearsals/preview")
    def preview_rehearsal(twin_id: str, body: RehearsalScenario) -> dict[str, Any]:
        twin_or_404(twin_id)
        try:
            row = memory.preview_rehearsal(twin_id, body.situation, body.language)
        except Refused:
            raise HTTPException(429, "Daily rehearsal limit reached") from None
        if row is None:
            raise HTTPException(503, "No prediction is available")
        return {"twin_id": twin_id, "rehearsal_id": row["rehearsal_id"]}

    @r.post("/v1/twins/{twin_id}/sea/rehearsals/{rehearsal_id}")
    def settle_rehearsal(twin_id: str, rehearsal_id: str, body: Outcome) -> dict[str, Any]:
        twin_or_404(twin_id)
        try:
            row = memory.settle_rehearsal(twin_id, rehearsal_id, correct=body.correct,
                                          outcome=body.outcome)
        except NotFound:
            raise HTTPException(404, "no such rehearsal") from None
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None
        return {"twin_id": twin_id, "rehearsal_id": row["rehearsal_id"], "state": row["state"]}

    @r.post("/v1/twins/{twin_id}/sea/rehearsals/{rehearsal_id}/feedback")
    def confirm_feedback(twin_id: str, rehearsal_id: str, body: DecisionFeedback) -> dict[str, Any]:
        twin_or_404(twin_id)
        try:
            return memory.save_decision_feedback(
                twin_id, rehearsal_id, body.feedback_id, body.choice, body.reason,
            )
        except NotFound:
            raise HTTPException(404, "No such rehearsal") from None
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None

    @r.post("/v1/twins/{twin_id}/sea/decision-feedback/price-replay")
    def confirm_price_replay(twin_id: str, body: PriceReplayFeedback) -> dict[str, Any]:
        twin_or_404(twin_id)
        try:
            return memory.save_price_replay(twin_id, body.feedback_id, body.language, body.point, body.reason)
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None

    @r.delete("/v1/twins/{twin_id}/sea/decision-feedback/{feedback_id}", status_code=204)
    def withdraw_feedback(twin_id: str, feedback_id: str) -> Response:
        twin_or_404(twin_id)
        try:
            memory.withdraw_decision_feedback(twin_id, feedback_id)
        except NotFound:
            raise HTTPException(404, "No such feedback") from None
        return Response(status_code=204)

    @r.get("/v1/twins/{twin_id}/sea/types")
    def types(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.type_proposals(twin_id)}

    @r.post("/v1/twins/{twin_id}/sea/types/discover")
    def discover(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.discover_types(twin_id)}

    @r.post("/v1/twins/{twin_id}/sea/types/{proposal_id}")
    def decide_type(twin_id: str, proposal_id: str, body: TypeDecision) -> dict[str, Any]:
        twin_or_404(twin_id)
        if body.action not in ("accept", "reject"):
            raise HTTPException(422, "action must be accept or reject")
        try:
            return {"twin_id": twin_id,
                    "proposal": memory.decide_type(twin_id, proposal_id, body.action)}
        except NotFound:
            raise HTTPException(404, "no such proposal") from None
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None

    @r.post("/v1/twins/{twin_id}/sea/relearn", status_code=202)
    def relearn(twin_id: str, background: BackgroundTasks) -> dict[str, Any]:
        twin = twin_or_404(twin_id)
        if (memory.store.get_state(twin_id, "doing") or {}).get("what") == "relearn":
            return {"twin_id": twin_id, "queued": False, "reason": "already relearning"}

        def run() -> None:
            try:
                memory.relearn(twin_id, owner_name=twin.get("display_name"))
            except Exception:       # a background job must never take the service with it
                memory.store.put_state(twin_id, "doing", {"what": "rest", "detail": ""})

        background.add_task(run)
        return {"twin_id": twin_id, "queued": True}

    @r.get("/v1/twins/{twin_id}/profile/temporal")
    def temporal_profile(twin_id: str, as_of: str | None = None) -> dict[str, Any]:
        twin_or_404(twin_id)
        cutoff = None
        if as_of:
            try:
                cutoff = datetime.fromisoformat(as_of)
            except ValueError:
                raise HTTPException(422, "as_of must be an ISO-8601 timestamp") from None
        return memory.temporal_profile(twin_id, as_of=cutoff)

    @r.get("/v1/twins/{twin_id}/profile/core")
    def core_memory(twin_id: str, refresh: bool = False) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.core_memory(twin_id, refresh=refresh)}

    @r.get("/v1/twins/{twin_id}/thoughts")
    def thoughts(twin_id: str) -> dict[str, Any]:
        twin_or_404(twin_id)
        return {"twin_id": twin_id, **memory.thoughts(twin_id)}

    @r.post("/v1/twins/{twin_id}/thoughts/stimulus")
    def perceive_stimuli(twin_id: str, body: StimulusBatch) -> dict[str, Any]:
        twin_or_404(twin_id)
        events = [ev.model_dump(exclude_none=True) for ev in body.events]
        return {"twin_id": twin_id, **memory.perceive_stimuli(
            twin_id, events=events, user_busy=body.user_busy, commit_reach=body.commit_reach,
        )}

    @r.post("/v1/twins/{twin_id}/thoughts/{thought_id}/feedback")
    def thought_feedback(twin_id: str, thought_id: str,
                         body: ThoughtFeedbackBody) -> dict[str, Any]:
        twin_or_404(twin_id)
        try:
            return {"twin_id": twin_id, **memory.thought_feedback(twin_id, thought_id, body.reaction)}
        except NotFound:
            raise HTTPException(404, "no such thought") from None
        except Refused as exc:
            raise HTTPException(409, str(exc)) from None

    return r
