"""The memory layer's one entry point. The twin holds one ``Memory`` and calls nothing else.

Framework-free on purpose: no FastAPI here. The twin mounts the HTTP routes; a separate memory
service later would mount the same calls behind its own. That is what makes "split it out when
it needs its own scaling" a change of transport rather than a rewrite.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime
from typing import Any

from . import consolidate as consolidating
from . import (
    behavior, gaps, kinds, mastery, proactive, profile_v2, promises, rehearse,
    retention, runtime, write,
)
from . import recall as recalling
from .embed import Embedder, build_embedder
from .layers import layer_of
from .nodes import add_evidence, public
from .ontology import SeaSchema, extend, load_schema
from .store import MemoryStore, Row, build_store, now
from .text import clip, norm_label

PROFILE_CHARS = 800
RECALL_CHARS = 1000


class NotFound(LookupError):
    pass


class Refused(PermissionError):
    pass


class Memory:
    def __init__(self, store: MemoryStore | None = None, backend: Any = None, *,
                 embedder: Embedder | None = None, schema: SeaSchema | None = None,
                 shadow: bool | None = None, keep_raw_hours: float | None = None,
                 clock: Callable[[], datetime] | None = None) -> None:
        self.store = store if store is not None else build_store()
        self.backend = backend
        self.embedder = embedder if embedder is not None else build_embedder()
        self.schema = schema or load_schema()
        self._extended: dict[tuple[str, int], SeaSchema] = {}
        self.shadow = (os.getenv("LOKA_MEMORY_SHADOW") == "1") if shadow is None else shadow
        self._clock = clock or now
        #: Hours uploaded text is kept in full; None keeps it (see retention.py).
        self.keep_raw_hours = (keep_raw_hours if keep_raw_hours is not None
                               else retention.keep_raw_from_env())

    def schema_for(self, twin_id: str) -> SeaSchema:
        """This twin's sea: the base ontology plus the kinds its owner approved."""
        ext = self.store.get_state(twin_id, "ontology_ext")
        if not ext or not ext.get("types"):
            return self.schema
        key = (twin_id, int(ext.get("version") or 0))
        if key not in self._extended:
            self._extended[key] = extend(self.schema, ext, twin_id=twin_id)
        return self._extended[key]

    def now(self) -> datetime:
        return self._clock()

    def health(self) -> dict[str, Any]:
        return {"ontology": self.schema.version, "embedder": bool(self.embedder),
                "shadow": self.shadow, "store": type(self.store).__name__,
                "keep_raw_hours": self.keep_raw_hours}

    # writing ─────────────────────────────────────────────────────────────────────────────
    def seed(self, twin_id: str, profile: Row, *, name: str | None = None,
             core: Row | None = None) -> list[Row]:
        return write.seed(self, twin_id, profile, name=name, core=core)

    def due_promises(self, twin_id: str, *,
                     within_hours: float = promises.SURFACE_WITHIN_HOURS) -> list[Row]:
        return promises.due(self, twin_id, within_hours=within_hours,
                            zone=self.store.get_state(twin_id, "zone"))

    # rehearsal ───────────────────────────────────────────────────────────────────────────
    def rehearse(self, twin_id: str) -> dict[str, Any]:
        runtime.set_doing(self, twin_id, "rehearse")
        try:
            return rehearse.run(self, twin_id)
        finally:
            runtime.set_doing(self, twin_id, "rest")

    def rehearsals(self, twin_id: str) -> dict[str, Any]:
        return rehearse.summary(self, twin_id)

    def settle_rehearsal(self, twin_id: str, rehearsal_id: str, *, correct: bool,
                         outcome: str = "") -> Row:
        try:
            return rehearse.settle(self, twin_id, rehearsal_id, correct=correct,
                                   outcome=outcome, by="owner")
        except LookupError:
            raise NotFound(rehearsal_id) from None
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def preview_rehearsal(self, twin_id: str, situation: str, language: str) -> Row | None:
        try:
            return rehearse.preview(self, twin_id, situation, language)
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def save_decision_feedback(self, twin_id: str, rehearsal_id: str, feedback_id: str,
                               choice: str, reason: str) -> Row:
        if rehearsal_id.startswith(rehearse.REPLAY_PREFIX):
            raise Refused("hypothetical_replay")
        try:
            return rehearse.save_feedback(self, twin_id, rehearsal_id, feedback_id, choice, reason)
        except LookupError:
            raise NotFound(rehearsal_id) from None
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def save_price_replay(self, twin_id: str, feedback_id: str, language: str,
                          point: int, reason: str) -> Row:
        try:
            return rehearse.save_price_replay(self, twin_id, feedback_id, language, point, reason)
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def withdraw_decision_feedback(self, twin_id: str, feedback_id: str) -> None:
        if not self.store.withdraw_feedback(twin_id, feedback_id, self.now()):
            raise NotFound(feedback_id)

    # new kinds ───────────────────────────────────────────────────────────────────────────
    def type_proposals(self, twin_id: str) -> dict[str, Any]:
        return kinds.proposals(self, twin_id)

    def discover_types(self, twin_id: str) -> dict[str, Any]:
        return kinds.discover(self, twin_id)

    def decide_type(self, twin_id: str, proposal_id: str, action: str, *,
                    by_owner: bool = True) -> Row:
        """accept | reject a drafted kind. Refused for anyone but the owner."""
        try:
            return kinds.decide(self, twin_id, proposal_id, action, by_owner=by_owner)
        except PermissionError as exc:
            raise Refused(str(exc)) from None
        except LookupError:
            raise NotFound(proposal_id) from None
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def relearn(self, twin_id: str, *, since: datetime | None = None,
                owner_name: str | None = None) -> dict[str, Any]:
        """Learn everything kept again, with the extractor as it is now."""
        runtime.set_doing(self, twin_id, "relearn")
        try:
            result = write.relearn(self, twin_id, since=since, owner_name=owner_name)
        finally:
            runtime.set_doing(self, twin_id, "rest")
        self.store.put_state(twin_id, "last_relearn", {**result, "at": self.now().isoformat(),
                                                       "ontology": self.schema.version})
        return result

    def purge_raw(self, twin_id: str) -> dict[str, Any]:
        return retention.purge(self, twin_id)

    def mark_reminded(self, twin_id: str, node_id: str) -> None:
        node = self._node(twin_id, node_id)
        node["attrs"]["reminded"] = self.now().isoformat()
        self.store.put_node(node)

    def ingest(self, twin_id: str, text: str, **kw: Any) -> dict[str, Any]:
        return write.ingest(self, twin_id, text, **kw)

    def absorb_material(self, twin_id: str, learned: list[Row], **kw: Any) -> list[Row]:
        return write.absorb_material(self, twin_id, learned, **kw)

    # recall ──────────────────────────────────────────────────────────────────────────────
    def recall(self, twin_id: str, query: str, **kw: Any) -> dict[str, Any]:
        return recalling.recall(self, twin_id, query, **kw)

    def core_memory(self, twin_id: str, *, refresh: bool = False) -> dict[str, Any]:
        """Letta-style persistent Core Memory block."""
        if refresh:
            return profile_v2.refresh_core_memory(self, twin_id)
        return profile_v2.get_core_memory(self, twin_id)

    def profile_text(self, twin_id: str, limit: int = PROFILE_CHARS) -> str:
        """The stable part of what the voice is given: backed by the persistent Core Memory block."""
        block = profile_v2.refresh_core_memory(self, twin_id)
        return clip(block.get("rendered_text") or "", limit)

    def temporal_profile(self, twin_id: str, *, as_of: datetime | None = None) -> dict[str, Any]:
        """Project the live sea at `as_of` into the 4-layer + 15-dimension Temporal Profile (P_t)."""
        return profile_v2.project(self, twin_id, as_of=as_of)

    def scene(self, twin_id: str, query: str, *, audience: str = "owner",
              trust: float = 1.0) -> dict[str, Any]:
        """What another agent (业鑫's) is handed: a stable profile and this turn's recall."""
        found = self.recall(twin_id, query, audience=audience, trust=trust)
        return {"profile": self.profile_text(twin_id) if audience == "owner" else "",
                "recall": recalling.render(found["chosen"], RECALL_CHARS),
                "chosen": found["chosen"], "diagnosis": found["diagnosis"],
                "behavior": found.get("traits", []) if audience == "owner" else [],
                "decision_feedback": rehearse.feedback_context(self, twin_id, query)
                if audience == "owner" else [],
                "gentle_thoughts": proactive.gentle_queue(self, twin_id)
                if audience == "owner" else [],
                "trace_id": found["trace_id"], "ontology_version": self.schema.version}

    # the frontier and self-study ─────────────────────────────────────────────────────────
    def frontier(self, twin_id: str) -> list[Row]:
        return [gaps.summary(g) for g in gaps.frontier(self.store, twin_id, self.now())]

    def ask_to_study(self, twin_id: str, topic: str, said: str | None = None) -> Row:
        """The owner said "go and look up X": a gap at the top of the frontier, with what they
        said as its evidence -- even a gap is not on the map without a reason it is there."""
        words = said or f"让它去学：{topic}"
        record = write.add_record(self, twin_id, words, speaker="owner", channel="chat")
        return gaps.open_gap(self.store, twin_id, topic, reason="asked",
                             ontology_version=self.schema.version, at=self.now(),
                             quote=words, record_id=record["record_id"])

    def begin_study(self, twin_id: str, gap_id: str) -> Row:
        gap = self._node(twin_id, gap_id)
        runtime.set_doing(self, twin_id, "study", gap["label"])
        runtime.spend_study(self, twin_id)
        return gaps.mark(self.store, gap, "studying", self.now())

    def finish_study(self, twin_id: str, gap_id: str | None, notes: Row | None, *,
                     who: str = "", topic: str | None = None,
                     examine: bool = True) -> dict[str, Any]:
        """What a study produced. ``notes`` is the research module's output (summary, points,
        sources, matters) or None when it found nothing."""
        at = self.now()
        gap = self._node(twin_id, gap_id) if gap_id else None
        runtime.set_doing(self, twin_id, "rest")
        if notes is None:
            if gap is not None:
                gaps.mark(self.store, gap, "failed", at)
            return {"concept": None, "quiz": None, "gap": gaps.summary(gap) if gap else None}
        concept = write.absorb_research(
            self, twin_id, topic=topic or (gap["label"] if gap else notes.get("title", "")),
            summary=str(notes.get("summary") or ""), points=list(notes.get("points") or []),
            sources=list(notes.get("sources") or []), matters=str(notes.get("matters") or ""),
            gap=gap)
        quiz = None
        if examine:
            sources = "\n".join(str(p.get("text")) for p in notes.get("points") or [])
            sources = f"{notes.get('summary') or ''}\n{sources}\n{notes.get('excerpt') or ''}"
            note_text = f"{notes.get('summary') or ''}\n" + "\n".join(
                f"- {p.get('text')}" for p in notes.get("points") or [])
            quiz = mastery.study_and_test(self, twin_id, concept, notes=note_text,
                                          sources=sources, who=who, at=at)
        if gap is not None:
            gaps.mark(self.store, gap, "closed", at, filled_by=concept)
        return {"concept": public(self.store.get_node(concept["node_id"]) or concept),
                "quiz": quiz, "gap": gaps.summary(self.store.get_node(gap["node_id"]))
                if gap else None}

    # the night and the heartbeat ─────────────────────────────────────────────────────────
    def consolidate(self, twin_id: str) -> dict[str, Any]:
        runtime.set_doing(self, twin_id, "consolidate")
        try:
            return consolidating.run(self, twin_id, self.now())
        finally:
            runtime.set_doing(self, twin_id, "rest")

    def decide(self, twin_id: str, zone: str | None = None) -> list[dict[str, Any]]:
        return runtime.decide(self, twin_id, zone=zone)

    def status(self, twin_id: str) -> dict[str, Any]:
        return runtime.status(self, twin_id)

    # consciousness-driven proactive thoughts ─────────────────────────────────────────────
    def thoughts(self, twin_id: str, *, zone: str | None = None) -> dict[str, Any]:
        return proactive.summary(self, twin_id, zone=zone)

    def perceive_stimuli(
        self,
        twin_id: str,
        events: list[dict[str, Any]] | None = None,
        *,
        zone: str | None = None,
        user_busy: bool = False,
        commit_reach: bool = True,
    ) -> dict[str, Any]:
        added = proactive.perceive_and_think(self, twin_id, events=events, zone=zone)
        gated = proactive.evaluate_gate(
            self, twin_id, zone=zone, user_busy=user_busy, commit_reach=commit_reach,
        )
        return {"added": added["added"], "expired": added["expired"], **gated}

    def thought_feedback(self, twin_id: str, thought_id: str, reaction: str) -> dict[str, Any]:
        try:
            return proactive.record_feedback(self, twin_id, thought_id, reaction)
        except LookupError:
            raise NotFound(thought_id) from None
        except ValueError as exc:
            raise Refused(str(exc)) from None

    def mark_owner_engaged(self, twin_id: str, *,
                           consumed_thought_ids: list[str] | None = None) -> None:
        proactive.mark_owner_engaged(self, twin_id, consumed_thought_ids=consumed_thought_ids)

    # reading the sea ─────────────────────────────────────────────────────────────────────
    def sea(self, twin_id: str, *, include_archived: bool = False) -> dict[str, Any]:
        states = ("candidate", "active", "dormant", "open", "studying", "waiting")
        if include_archived:
            states = (*states, "archived", "closed")
        nodes = [n for n in self.store.list_nodes(twin_id, states=states)
                 if not n.get("superseded_by") and (include_archived or behavior.current(n, self.now()))]
        ids = {n["node_id"] for n in nodes}
        edges = [{k: e[k] for k in ("src", "dst", "rel", "weight", "co_activations")}
                 for e in self.store.list_edges(twin_id) if e["src"] in ids and e["dst"] in ids]
        out_nodes = []
        for n in nodes:
            row = public(n)
            row["layer"] = layer_of(n["kind"])
            row["evidence_count"] = len(self.store.list_evidence(n["node_id"]))
            out_nodes.append(row)
        regions: dict[str, int] = {}
        for n in nodes:
            if n.get("region"):
                regions[n["region"]] = regions.get(n["region"], 0) + 1
        return {"twin_id": twin_id, "nodes": out_nodes, "edges": edges,
                "regions": [{"name": k, "size": v} for k, v in sorted(
                    regions.items(), key=lambda kv: kv[1], reverse=True)],
                "stats": consolidating.stats(self.store, twin_id),
                "ontology_version": self.schema.version}

    def node(self, twin_id: str, node_id: str) -> dict[str, Any]:
        n = self._node(twin_id, node_id)
        evidence = []
        for e in self.store.list_evidence(node_id):
            record = self.store.get_record(e["record_id"]) if e.get("record_id") else None
            source = None
            if record and record["twin_id"] == twin_id:
                purged = bool((record.get("meta") or {}).get("purged_at"))
                # Research stores notes and a URL rather than the site's original text.
                raw = record["text"] if record["channel"] != "research" and not purged else ""
                excerpt = None
                if raw:
                    if len(raw) <= 1500:
                        excerpt = raw
                    elif e["quote"] and (offset := raw.find(e["quote"])) >= 0:
                        excerpt = raw[max(0, offset - 350):offset + min(len(e["quote"]) + 350, 1150)]
                said_at = record["said_at"]
                source = {"speaker": record["speaker"], "channel": record["channel"],
                          "said_at": said_at.isoformat() if isinstance(said_at, datetime) else said_at,
                          "excerpt": excerpt, "purged": purged}
            evidence.append({"level": e["level"], "quote": e["quote"],
                             "source_url": e.get("source_url"), "record": source})
        links = []
        for e in self.store.list_edges(twin_id):
            if node_id not in (e["src"], e["dst"]):
                continue
            other_id = e["dst"] if e["src"] == node_id else e["src"]
            other = self.store.get_node(other_id)
            if other is not None:
                links.append({"rel": e["rel"], "direction": "out" if e["src"] == node_id
                              else "in", "node_id": other_id, "label": other["label"],
                              "kind": other["kind"], "weight": e["weight"]})
        history = []
        prev = (n.get("attrs") or {}).get("supersedes")
        while prev:
            old = self.store.get_node(prev)
            if old is None:
                break
            history.append({"node_id": old["node_id"], "label": old["label"],
                            "version": old["version"]})
            prev = (old.get("attrs") or {}).get("supersedes")
        return {**public(n), "layer": layer_of(n["kind"]), "evidence": evidence,
                "links": links, "history": history}

    def snapshots(self, twin_id: str) -> list[Row]:
        return [{"day": s["day"], "stats": s["stats"]} for s in self.store.list_snapshots(
            twin_id)]

    def traces(self, twin_id: str, limit: int = 20) -> list[Row]:
        out = []
        for t in self.store.list_traces(twin_id, limit=limit):
            out.append({**t, "created_at": t["created_at"].isoformat()
                        if isinstance(t["created_at"], datetime) else t["created_at"]})
        return out

    # the owner's hand on it ──────────────────────────────────────────────────────────────
    def correct(self, twin_id: str, node_id: str, action: str, *,
                label: str | None = None, summary: str | None = None,
                by_owner: bool = True) -> dict[str, Any] | None:
        """right | wrong | edit | delete | seal | unseal | confirm | drop | prioritize.

        Every one of these is the owner's act. ``by_owner=False`` exists so that the twin's
        own code paths cannot use this to rewrite a value: the ontology forbids it, and this
        is where that is enforced.
        """
        n = self._node(twin_id, node_id)
        at = self.now()
        if n["kind"] == "value" and not by_owner and action in ("edit", "confirm", "right"):
            raise Refused(self.schema.forbids("revise_value") or "forbidden")
        if action == "delete":
            self.store.delete_node(node_id)
            return None
        if action == "right":
            n["q"] = max(float(n["q"]), 0.95)
            n["attrs"]["verdict"] = "right"
            n["attrs"]["evidence_type"] = "self_confirmed"
            if n["state"] == "candidate" and n["kind"] not in ("value",):
                n["state"] = "active"
        elif action == "wrong":
            n["attrs"]["verdict"] = "wrong"
            if n["kind"] == "concept":
                mastery.owner_corrects(self, n, at)
                n = self.store.get_node(node_id) or n
            else:
                n["q"] = min(float(n["q"]), 0.2)
                n["state"] = "archived"
        elif action == "edit":
            if label:
                n["label"], n["norm_label"] = clip(label, 60), norm_label(label)
            if summary is not None:
                n["summary"] = clip(summary, 400)
            add_evidence(self.store, n, level="quote", quote=f"本人修改：{label or summary}")
            n["q"] = 1.0
        elif action in ("seal", "unseal"):
            n["sealed"] = action == "seal"
        elif action == "confirm":
            if n["kind"] != "value":
                raise Refused("only a value is confirmed")
            n["state"], n["locked"], n["q"] = "active", True, 1.0
            n["attrs"]["needs_owner_confirm"] = False
            n["attrs"]["confirmed_at"] = at.isoformat()
            n["attrs"]["evidence_type"] = "self_confirmed"
            history = self.store.get_state(twin_id, "value_history") or []
            history.append({"at": at.isoformat(), "node_id": node_id, "label": n["label"],
                            "act": "confirm"})
            self.store.put_state(twin_id, "value_history", history)
        elif action == "drop":
            if n["kind"] != "gap":
                raise Refused("only a gap is dropped")
            gaps.mark(self.store, n, "dropped", at)
            return gaps.summary(n)
        elif action == "prioritize":
            if n["kind"] != "gap":
                raise Refused("only a gap is prioritized")
            n["attrs"]["reason"] = "asked"
            n["state"] = "open" if n["state"] in ("waiting", "dropped") else n["state"]
            n["attrs"]["priority"] = gaps.priority(self.store, n, at)
        else:
            raise Refused(f"unknown action {action}")
        n["updated_at"] = at
        self.store.put_node(n)
        profile_v2.refresh_core_memory(self, twin_id, at=at)
        return public(n)

    def _node(self, twin_id: str, node_id: str) -> Row:
        n = self.store.get_node(node_id)
        if n is None or n["twin_id"] != twin_id:
            raise NotFound(node_id)
        return n
