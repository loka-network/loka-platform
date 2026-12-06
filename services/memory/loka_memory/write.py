"""The write path: something said or read -> a record -> checked proposals -> the sea.

Four ways in, each with its own origin, because where a memory came from decides what it may
be used for:

    seed       registration          owner_said     the first handful of nodes, day one
    ingest     the owner talking     owner_said     extracted, gated, with quotes
    material   things they handed    owner_material lines learning.py already quote-checked
    research   pages it read itself  research       about=world: its knowledge, not their view
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from . import extract as extracting
from . import behavior, gaps, rehearse
from .gate import initial_state, promote
from .nodes import add_evidence, find, link, mention, new_id, new_node
from .store import Row
from .text import clip, norm_label

#: How many touched nodes get weak co-occurrence edges to each other. Beyond this a long
#: message would wire everything to everything.
CO_OCCUR_MAX = 6


def _embed(mem: Any, nodes: list[Row]) -> None:
    if mem.embedder is None or not nodes:
        return
    vectors = mem.embedder.embed([f"{n['label']} {n.get('summary') or ''}" for n in nodes])
    if vectors:
        for node, vec in zip(nodes, vectors, strict=False):
            node["embedding"] = vec


def owner_node(mem: Any, twin_id: str, name: str | None = None) -> Row:
    """The person this twin belongs to: one node, made on first need."""
    for node in mem.store.list_nodes(twin_id, kinds=("person",)):
        if (node.get("attrs") or {}).get("is_owner"):
            return node
    node = new_node(twin_id, "person", name or "我",
                    ontology_version=mem.schema_for(twin_id).version,
                    origin="system", state="active", q=1.0, s=1.0, at=mem.now(),
                    attrs={"is_owner": True, "privacy": 0.3})
    mem.store.put_node(node)
    return node


def add_record(mem: Any, twin_id: str, text: str, *, speaker: str, channel: str,
               said_at: datetime | None = None, meta: Row | None = None) -> Row:
    row = {"record_id": new_id("r"), "twin_id": twin_id, "said_at": said_at or mem.now(),
           "speaker": speaker, "channel": channel, "text": text, "meta": meta or {}}
    mem.store.add_record(row)
    return row


def _seen(mem: Any, node: Row, record: Row) -> bool:
    """Whether this node already has evidence from this record -- i.e. it was learned from it
    before, and learning it again must not count as hearing it again."""
    return any(e.get("record_id") == record["record_id"]
               for e in mem.store.list_evidence(node["node_id"]))


def _touch(mem: Any, twin_id: str, kind: str, label: str, *, summary: str, quote: str,
           record: Row, origin: str, at: datetime, about: str = "owner",
           e: float = 0.0, s: float = 0.5, attrs: Row | None = None,
           relearn: bool = False) -> tuple[Row, bool]:
    """Find-or-create, count the mention, attach the quote. Returns (node, created)."""
    node = find(mem.store, twin_id, kind, label)
    if relearn and node is not None and _seen(mem, node, record):
        return node, False
    created = node is None
    if node is None:
        node = new_node(twin_id, kind, label, ontology_version=mem.schema_for(twin_id).version,
                        summary=summary, about=about, origin=origin,
                        state=initial_state(kind, origin), at=at, e=e, s=s,
                        q=0.8 if origin in ("owner_said", "owner_material") else 0.6)
        if attrs:
            node["attrs"].update(attrs)
    elif summary and len(summary) > len(node.get("summary") or ""):
        node["summary"] = summary
    node["e"] = max(float(node.get("e") or 0), e)
    node["s"] = max(float(node.get("s") or 0), s)
    mention(node, at, by_owner=origin in ("owner_said", "owner_material"))
    promote(node)
    mem.store.put_node(node)
    if quote:
        add_evidence(mem.store, node, level="quote", quote=quote,
                     record_id=record["record_id"])
    return node, created


def _set_fact(mem: Any, twin_id: str, subject_node: Row, attribute: str, value: str, *,
              quote: str, record: Row, origin: str, at: datetime,
              relearn: bool = False) -> Row | None:
    """A fact slot. A different value for the same slot supersedes the old one, which stays
    as history: "she worked at A" is still true of the past after she moves to B."""
    slot = f"{subject_node['norm_label']}:{norm_label(attribute)}"
    label = f"{subject_node['label']}的{attribute}：{value}"
    current = None
    for node in mem.store.list_nodes(twin_id, kinds=("fact",), states=("active", "dormant",
                                                                          "candidate")):
        if node.get("slot_key") == slot and not node.get("superseded_by"):
            current = node
            break
    if relearn and current is not None:
        if _seen(mem, current, record):
            return current
        # Read again from an old record: what is current now may have been said after it, and
        # an old value must not overwrite a newer one. Only a slot it never filled is filled.
        newer = current.get("last_mentioned_at") or current.get("created_at")
        if newer is not None and newer >= at:
            return None
    if current is not None and norm_label(current["summary"]) == norm_label(value):
        mention(current, at, by_owner=True)
        mem.store.put_node(current)
        add_evidence(mem.store, current, level="quote", quote=quote,
                     record_id=record["record_id"])
        return current
    sys_now = mem.now().isoformat()
    fact = new_node(
        twin_id, "fact", label, ontology_version=mem.schema_for(twin_id).version,
        summary=value, origin=origin, state="active", at=at, q=0.85,
        slot_key=slot, version=(current["version"] + 1) if current else 1,
        attrs={
            "subject_id": subject_node["node_id"], "attribute": attribute,
            "valid_from": at.isoformat(), "valid_to": None,
            "valid_at": at.isoformat(), "invalid_at": None, "expired_at": None,
            "ingested_at": sys_now,
        },
    )
    mention(fact, at, by_owner=True)
    if current is not None:
        current["superseded_by"] = fact["node_id"]
        current["state"] = "archived"
        current["updated_at"] = at
        current["attrs"]["valid_to"] = at.isoformat()
        current["attrs"]["invalid_at"] = at.isoformat()
        current["attrs"]["expired_at"] = sys_now
        mem.store.put_node(current)
        fact["attrs"]["supersedes"] = current["node_id"]
    mem.store.put_node(fact)
    evidence_id = add_evidence(mem.store, fact, level="quote", quote=quote,
                               record_id=record["record_id"])
    if mem.schema_for(twin_id).allows("concerns", "fact", subject_node["kind"]):
        link(mem.store, twin_id, fact["node_id"], subject_node["node_id"], "concerns",
             weight=0.6, evidence_id=evidence_id)
    _detect_fact_conflicts(mem, twin_id, subject_node, fact, attribute, value)
    return fact


_NEG_MARKS = ("不", "没", "非", "拒绝", "禁止", "取消", "停止", "no ", "not ", "never ", "cancel")


def _detect_fact_conflicts(
    mem: Any, twin_id: str, subject_node: Row, new_fact: Row, attribute: str, value: str,
) -> list[str]:
    """Graphiti-style local conflict detection: inspect only active facts about the same subject."""
    if not mem.schema_for(twin_id).allows("contradicts", "fact", "fact"):
        return []
    new_attr = norm_label(attribute)
    new_val = norm_label(value)
    new_neg = any(m in value.lower() for m in _NEG_MARKS)
    conflicts: list[str] = []

    # Collect active facts referencing this subject (via attrs.subject_id or concerns edge)
    linked_ids = {
        e["src"] for e in mem.store.list_edges(twin_id)
        if e["rel"] == "concerns" and e["dst"] == subject_node["node_id"]
    }
    for other in mem.store.list_nodes(twin_id, kinds=("fact",), states=("active",)):
        if other["node_id"] == new_fact["node_id"] or other.get("superseded_by"):
            continue
        if other.get("slot_key") == new_fact.get("slot_key"):
            continue
        other_subj = (other.get("attrs") or {}).get("subject_id")
        if other_subj != subject_node["node_id"] and other["node_id"] not in linked_ids:
            continue
        other_attr = norm_label(str((other.get("attrs") or {}).get("attribute") or other["label"]))
        other_val = norm_label(str(other.get("summary") or ""))
        if not other_val or other_val == new_val:
            continue
        # Detect conflict when attribute names strongly overlap OR values are direct polarity opposites
        attr_overlap = bool(new_attr and other_attr and (new_attr in other_attr or other_attr in new_attr))
        other_neg = any(m in (other.get("summary") or "").lower() for m in _NEG_MARKS)
        polarity_flip = (new_neg != other_neg) and (
            new_val.lstrip("不没非") in other_val or other_val.lstrip("不没非") in new_val
        )
        if attr_overlap or polarity_flip:
            link(mem.store, twin_id, new_fact["node_id"], other["node_id"], "contradicts", weight=0.8)
            conflicts.append(other["node_id"])
    return conflicts


def local_day(at: datetime, zone: str | None) -> str:
    try:
        return at.astimezone(ZoneInfo(zone or "UTC")).date().isoformat()
    except Exception:
        return at.date().isoformat()


def ingest(mem: Any, twin_id: str, text: str, *, speaker: str = "owner",
           channel: str = "chat", said_at: datetime | None = None,
           owner_name: str | None = None, zone: str | None = None) -> dict[str, Any]:
    """Record it; if the owner said it, extract and write what passes the gate."""
    at = said_at or mem.now()
    record = add_record(mem, twin_id, text, speaker=speaker, channel=channel, said_at=at)
    out: dict[str, Any] = {"record_id": record["record_id"], "written": [], "rejected": []}
    if speaker != "owner" or len(text.strip()) < 4:
        return out
    if zone and mem.store.get_state(twin_id, "zone") != zone:
        mem.store.put_state(twin_id, "zone", zone)
    result = extracting.extract(mem.backend, mem.schema_for(twin_id), text,
                                today=local_day(at, zone))
    if result is None:
        out["skipped"] = "no_model"
        return out
    applied = apply(mem, twin_id, record, result, origin="owner_said", owner_name=owner_name)
    if not applied.get("shadow"):
        # Talking about something it rehearsed may be the outcome: settle it if so.
        applied["settled"] = rehearse.from_conversation(
            mem, twin_id, text, {w["node_id"] for w in applied["written"]})
    return {**out, **applied}


def apply(mem: Any, twin_id: str, record: Row, result: dict[str, Any], *, origin: str,
          owner_name: str | None = None, relearn: bool = False) -> dict[str, Any]:
    """Write one record's checked proposals into the sea.

    ``relearn``: the record was read before (by an older extractor, model or ontology). What
    was already learned from it is left alone -- not counted as a second mention, not given a
    second copy of the quote -- and only what is new is added. An old record never overwrites
    a fact that was stated after it.
    """
    at = record["said_at"]
    out: dict[str, Any] = {"record_id": record["record_id"], "written": [],
                           "rejected": result["rejected"]}
    meta = dict(record.get("meta") or {})
    meta.update({"extraction": {k: result[k] for k in ("nodes", "facts", "links", "event",
                                                        "judgment", "rejected")},
                 "ontology_version": mem.schema_for(twin_id).version})
    meta["extraction"]["personality"] = result.get("personality", [])
    if relearn:
        meta["relearned_at"] = mem.now().isoformat()
    if mem.shadow:
        # Shadow mode: what it would have written is kept on the record for review, and the
        # sea is not touched. New extractors run this way until spot checks clear the bar.
        meta["shadow"] = True
        mem.store.update_record(record["record_id"], meta=meta)
        out["shadow"] = True
        return out

    owner = owner_node(mem, twin_id, owner_name)
    sea = mem.schema_for(twin_id)
    by_label: dict[str, Row] = {"我": owner}
    touched: list[Row] = []
    fresh: list[Row] = []
    sig, emo = result["significance"], result["emotion"]

    for item in result["nodes"]:
        node, created = _touch(mem, twin_id, item["kind"], item["label"],
                               summary=item["summary"], quote=item["quote"], record=record,
                               origin=origin, at=at, e=emo * 0.5, s=sig,
                               relearn=relearn)
        if node["kind"] == "promise" and item.get("due") \
                and node["attrs"].get("due_at") != item["due"]:
            # A promise restated with a (new) day: that is the day now, and it has not been
            # reminded about for this day yet.
            node["attrs"]["due_at"] = item["due"]
            node["attrs"].pop("reminded", None)
            mem.store.put_node(node)
        by_label[item["label"]] = node
        touched.append(node)
        if created:
            fresh.append(node)
            if node["kind"] == "concept":
                # A term it has never seen, used by the owner: the first thing on the frontier.
                gaps.open_gap(mem.store, twin_id, node["label"], reason="unknown_term",
                              ontology_version=mem.schema_for(twin_id).version, at=at, about=node,
                              quote=item["quote"], record_id=record["record_id"])

    for item in result["facts"]:
        subject = by_label.get(item["subject"]) or (
            owner if item["subject"] == "我" else
            find(mem.store, twin_id, "project", item["subject"])
            or find(mem.store, twin_id, "person", item["subject"]))
        if subject is None:
            subject, _ = _touch(mem, twin_id, "person", item["subject"], summary="",
                                quote=item["quote"], record=record, origin=origin,
                                at=at, relearn=relearn)
        fact = _set_fact(mem, twin_id, subject, item["attribute"], item["value"],
                         quote=item["quote"], record=record, origin=origin, at=at,
                         relearn=relearn)
        if fact is not None:
            touched.append(fact)

    for key, kind in (("event", "event"), ("judgment", "judgment")):
        item = result.get(key)
        if item is None:
            continue
        if kind == "event" and max(sig, emo) < 0.5:
            continue          # only what mattered becomes an episode
        node, created = _touch(mem, twin_id, kind, item["label"], summary=item["summary"],
                               quote=item["quote"], record=record, origin=origin,
                               at=at, e=emo, s=sig, relearn=relearn,
                               attrs={"happened_at": at.isoformat()} if kind == "event"
                               else None)
        touched.append(node)
        if created:
            fresh.append(node)
        for other in touched:
            if other is not node and sea.allows("concerns", kind, other["kind"]):
                link(mem.store, twin_id, node["node_id"], other["node_id"], "concerns",
                     weight=0.5)

    for promise in [n for n in touched if n["kind"] == "promise"]:
        for other in touched:
            if other is not promise and sea.allows("concerns", "promise", other["kind"]):
                link(mem.store, twin_id, promise["node_id"], other["node_id"], "concerns",
                     weight=0.5)

    for item in result["links"]:
        src, dst = by_label.get(item["src"]), by_label.get(item["dst"])
        if src is not None and dst is not None:
            link(mem.store, twin_id, src["node_id"], dst["node_id"], item["rel"], weight=0.5,
                 bump=0.0 if relearn else 0.1)

    live = [n for n in touched if n["state"] != "candidate"][:CO_OCCUR_MAX]
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            link(mem.store, twin_id, a["node_id"], b["node_id"], "co_occurs", weight=0.1,
                 bump=0.0 if relearn else 0.05)

    if origin == "owner_said":
        for item in result.get("personality", []):
            observation = behavior.write(mem, twin_id, record, item)
            if observation is not None:
                touched.append(observation)

    _embed(mem, fresh)
    for node in fresh:
        if node.get("embedding"):
            mem.store.put_node(node)
    mem.store.update_record(record["record_id"], meta=meta)
    if touched:
        from . import profile_v2
        profile_v2.refresh_core_memory(mem, twin_id, at=at)
    out["written"] = [{"node_id": n["node_id"], "kind": n["kind"], "label": n["label"],
                       "state": n["state"]} for n in touched]
    return out


#: Records read again by ``relearn``: what the owner said, and what they handed over.
RELEARN_CHANNELS = ("chat", "material")


def relearn(mem: Any, twin_id: str, *, since: datetime | None = None,
            owner_name: str | None = None, limit: int = 2000) -> dict[str, Any]:
    """Read every kept record again with the extractor, model and ontology as they are now.

    The reason raw records are kept at all: the extractor is a 9B model and its prompt and the
    ontology will change many times, and each time, everything already said can be learned
    again -- better -- instead of only what is said from then on. Records whose text was
    cleared are skipped; what was already learned from a record is not counted twice.
    """
    def census() -> tuple[set[str], int]:
        nodes = mem.store.list_nodes(twin_id)
        return ({n["node_id"] for n in nodes},
                sum(len(mem.store.list_evidence(n["node_id"])) for n in nodes))

    known, evidence_before = census()
    done = {"records": 0, "skipped": 0, "no_model": 0}
    for record in mem.store.list_records(twin_id, limit=limit, since=since):
        if record["speaker"] != "owner" or record["channel"] not in RELEARN_CHANNELS \
                or (record.get("meta") or {}).get("purged_at") or len(record["text"]) < 4:
            done["skipped"] += 1
            continue
        zone = mem.store.get_state(twin_id, "zone")
        result = extracting.extract(mem.backend, mem.schema_for(twin_id), record["text"],
                                    today=local_day(record["said_at"], zone))
        if result is None:
            done["no_model"] += 1
            continue
        origin = "owner_material" if record["channel"] == "material" else "owner_said"
        apply(mem, twin_id, record, result, origin=origin, owner_name=owner_name, relearn=True)
        done["records"] += 1
    # What it actually learned this time: things it did not know at all, and new evidence for
    # things it did. Touching what it already knew is not learning, and is not counted.
    now_known, evidence_after = census()
    done["new_nodes"] = len(now_known - known)
    done["new_evidence"] = max(0, evidence_after - evidence_before)
    return done


def seed(mem: Any, twin_id: str, profile: Row, *, name: str | None = None,
         core: Row | None = None) -> list[Row]:
    """Registration, made into the first nodes, so day one is not an empty sea.

    Only what they wrote, with what they wrote as the evidence. The core question is a value
    *candidate*: it is what this twin is for, in their words, and still theirs to confirm.
    """
    at = mem.now()
    lines = []
    for key in ("about", "background", "current_thing"):
        if profile.get(key):
            lines.append(f"{key}: {profile[key]}")
    record = add_record(mem, twin_id, "\n".join(lines) or (name or ""),
                        speaker="owner", channel="registration", said_at=at)
    owner = owner_node(mem, twin_id, name)
    made: list[Row] = [owner]
    about = str(profile.get("about") or "").strip()
    if about:
        owner["summary"] = clip(about, 400)
        mem.store.put_node(owner)
        add_evidence(mem.store, owner, level="quote", quote=about,
                     record_id=record["record_id"])
    current = str(profile.get("current_thing") or "").strip()
    if current:
        node, _ = _touch(mem, twin_id, "project", clip(current, 40), summary=current,
                         quote=current, record=record, origin="owner_said", at=at, s=0.8)
        link(mem.store, twin_id, owner["node_id"], node["node_id"], "works_on", weight=0.7)
        made.append(node)
    question = str((core or {}).get("question") or "").strip()
    if question:
        node = find(mem.store, twin_id, "value", question)
        if node is None:
            node = new_node(twin_id, "value", clip(question, 60),
                            ontology_version=mem.schema_for(twin_id).version, summary=question,
                            origin="owner_said", state="candidate", at=at, s=0.9,
                            attrs={"needs_owner_confirm": True, "privacy": 0.6})
            mem.store.put_node(node)
            add_evidence(mem.store, node, level="quote", quote=question,
                         record_id=record["record_id"])
            made.append(node)
    _embed(mem, made)
    for node in made:
        if node.get("embedding"):
            mem.store.put_node(node)
    return made


def absorb_material(mem: Any, twin_id: str, learned: list[Row], *, title: str,
                    excerpt: str, owner_name: str | None = None) -> list[Row]:
    """Lines learning.py drew from something they handed over (already quote-checked
    against the material). Each becomes a fact about the owner with the quote as evidence."""
    if not learned:
        return []
    at = mem.now()
    record = add_record(mem, twin_id, clip(excerpt, 4000), speaker="owner",
                        channel="material", said_at=at, meta={"title": title})
    owner = owner_node(mem, twin_id, owner_name)
    out = []
    for item in learned:
        if item.get("verdict") == "wrong" or not item.get("text"):
            continue
        node, _ = _touch(mem, twin_id, "fact", item["text"], summary=item["text"],
                         quote=item.get("quote") or "", record=record,
                         origin="owner_material", at=at,
                         attrs={"about_kind": item.get("about"), "material": title})
        link(mem.store, twin_id, node["node_id"], owner["node_id"], "concerns", weight=0.5)
        out.append(node)
    _embed(mem, out)
    for node in out:
        if node.get("embedding"):
            mem.store.put_node(node)
    return out


def absorb_research(mem: Any, twin_id: str, *, topic: str, summary: str,
                    points: list[Row], sources: list[Row], matters: str = "",
                    gap: Row | None = None) -> Row:
    """What it read on the web, as its own knowledge: a concept (about=world) with each point
    as evidence tied to the page, the pages as source nodes, and the gap it was for, if any."""
    at = mem.now()
    record = add_record(mem, twin_id, f"{topic}\n{summary}", speaker="web",
                        channel="research", said_at=at,
                        meta={"sources": sources, "points": points})
    concept, _ = _touch(mem, twin_id, "concept", topic, summary=summary, quote="",
                        record=record, origin="research", at=at, about="world",
                        attrs={"matters": matters} if matters else None)
    concept["state"] = "active"
    mem.store.put_node(concept)
    for src in sources:
        url = str(src.get("url") or "")
        if not url:
            continue
        page, _ = _touch(mem, twin_id, "source", clip(str(src.get("title") or url), 60),
                         summary=url, quote="", record=record, origin="research", at=at,
                         about="world", attrs={"url": url})
        link(mem.store, twin_id, concept["node_id"], page["node_id"], "learned_from",
             weight=0.6)
    urls = [str(s.get("url") or "") for s in sources]
    for point in points:
        index = int(point.get("source") or 1) - 1
        add_evidence(mem.store, concept, level="observation", quote=str(point.get("text")),
                     record_id=record["record_id"],
                     source_url=urls[index] if 0 <= index < len(urls) else None)
    # Tie it to what they are working on, so it surfaces when that comes up.
    about_id = (gap or {}).get("attrs", {}).get("about_node")
    if about_id and about_id != concept["node_id"]:
        about = mem.store.get_node(about_id)
        sea = mem.schema_for(twin_id)
        if about is not None and sea.allows("explains", "concept", about["kind"]):
            link(mem.store, twin_id, concept["node_id"], about_id, "explains", weight=0.6)
    for project in mem.store.list_nodes(twin_id, kinds=("project",), states=("active",)):
        if norm_label(topic) and (norm_label(project["label"]) in norm_label(summary + matters)
                                  or norm_label(topic) in project["norm_label"]):
            link(mem.store, twin_id, concept["node_id"], project["node_id"], "explains",
                 weight=0.5)
    _embed(mem, [concept])
    if concept.get("embedding"):
        mem.store.put_node(concept)
    return concept
