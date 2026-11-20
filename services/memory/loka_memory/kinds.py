"""New kinds of thing: noticed by the twin, proposed as drafts, added only by the owner.

The base sea has a dozen kinds -- person, project, fact, promise... -- and they are the same for
everyone. They are not enough for anyone in particular: a trader keeps talking about positions,
a founder about customers, and each of those gets squeezed into "fact" or "project", losing what
it has (a position has a symbol, a cost, a size) and what it connects to.

So at night the twin looks for a kind of thing that keeps coming up and that no type fits, and
writes it up as a draft: a name, what it means, its properties, and which memories already are
one. The draft changes nothing. When the owner accepts it, the type is added to *their* sea
(the base ontology plus their extension, checked by CΩ as one ontology), the memories it named
move into it, and from then on the extractor reads them as what they are. This is the platform
ontology's rule -- the model proposes, a person approves -- applied to one person's mind.

Every proposal is checked by rule before anyone sees it: a real name, not a type that exists or
was turned down, properties of types Ω has, enough distinct existing memories behind it, and an
ontology that still loads with it added.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime
from typing import Any

from loka_ontology import OntologyLoadError

from .model import STR, arr, ask, obj
from .ontology import ROOT, extend
from .store import Row
from .text import clip, parse_object

#: How many distinct memories must already be one before a kind is worth proposing.
MIN_MEMBERS = 4
#: What it reads to notice a kind: the things that get squeezed when no type fits.
LOOK_AT = ("fact", "topic", "project", "concept", "event")
MAX_PROPERTIES = 6
OPEN_DRAFTS = 3
BASE_TYPES = ("string", "integer", "double", "boolean", "timestamp", "date")
LINKABLE = ("person", "project", "topic", "concept")
NAME = re.compile(r"^[A-Z][A-Za-z]{2,30}$")
PROP = re.compile(r"^[a-z][a-z_]{1,29}$")

PROMPT = """发现新类型：下面是一个人记忆里的条目（每条有编号）。现有的记忆类型是：{kinds}。
找出**反复出现、但现有类型都装不下**的一类东西：至少 {n} 条不同条目都属于它，而且它有自己的属性。
比如做交易的人常说的「仓位」（标的、成本、比例），做销售的人常说的「客户」。
没有就返回空列表，不要硬凑；已经被拒绝过的不要再提：{rejected}。

{items}

输出：{{"types":[{{"name":"英文类型名，首字母大写，如 Position","label":"中文名",
"hint":"一句话说明这类东西是什么","properties":[{{"name":"英文小写属性名","type":"string"}}],
"ids":["m1","m2","m3","m4"],"related_to":["project"]}}]}}
属性类型只能是：string / integer / double / boolean / timestamp / date；
related_to 只能从 {linkable} 里选。"""

SCHEMA = obj({"types": arr(obj({
    "name": STR, "label": STR, "hint": STR,
    "properties": arr(obj({"name": STR, "type": {"type": "string", "enum": list(BASE_TYPES)}})),
    "ids": arr(STR), "related_to": arr({"type": "string", "enum": list(LINKABLE)}),
}))})


def _state(mem: Any, twin_id: str) -> tuple[list[Row], dict[str, Any]]:
    proposals = mem.store.get_state(twin_id, "type_proposals") or []
    ext = mem.store.get_state(twin_id, "ontology_ext") or {"version": 0, "types": [],
                                                            "relations": []}
    return proposals, ext


def discover(mem: Any, twin_id: str, at: datetime | None = None) -> dict[str, Any]:
    """The night's step: at most one new draft, and only one that passes every check."""
    at = at or mem.now()
    proposals, ext = _state(mem, twin_id)
    if sum(1 for p in proposals if p["status"] == "draft") >= OPEN_DRAFTS:
        return {"proposed": 0, "why": "drafts_waiting"}
    schema = mem.schema_for(twin_id)
    pool = [n for n in mem.store.list_nodes(twin_id, kinds=LOOK_AT, states=("active",))
            if not (n.get("attrs") or {}).get("is_owner")]
    if len(pool) < MIN_MEMBERS * 2 or mem.backend is None:
        return {"proposed": 0, "why": "too_little"}
    ids = {f"m{i + 1}": n for i, n in enumerate(pool[-60:])}
    listing = "\n".join(f"{k}. [{n['kind']}] {n['label']}" +
                        (f"：{clip(n.get('summary') or '', 60)}" if n.get("summary")
                         and n["summary"] not in n["label"] else "")
                        for k, n in ids.items())
    rejected = [p["name"] for p in proposals if p["status"] == "rejected"]
    reply = ask(mem.backend, "只输出 JSON。", PROMPT.format(
        kinds="、".join(schema.kinds()), n=MIN_MEMBERS, rejected="、".join(rejected) or "无",
        items=listing, linkable=" / ".join(LINKABLE)), SCHEMA)
    for raw in (parse_object(reply[0] if reply else None) or {}).get("types") or []:
        draft = _checked(mem, twin_id, raw, ids, proposals, ext)
        if draft is None:
            continue
        draft.update({"id": f"tp_{uuid.uuid4().hex[:8]}", "status": "draft",
                      "proposed_at": at.isoformat()})
        proposals.append(draft)
        mem.store.put_state(twin_id, "type_proposals", proposals)
        return {"proposed": 1, "name": draft["name"]}
    return {"proposed": 0, "why": "nothing_passed"}


def _checked(mem: Any, twin_id: str, raw: Any, ids: dict[str, Row], proposals: list[Row],
             ext: dict[str, Any]) -> Row | None:
    """The rules a draft must pass. The model's word is not enough for any of them."""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    schema = mem.schema_for(twin_id)
    taken = {k.lower() for k in schema.kinds()} | {ROOT.lower()}
    seen = {p["name"].lower() for p in proposals}
    if not NAME.match(name) or name.lower() in taken or name.lower() in seen:
        return None
    members = [ids[i]["node_id"] for i in dict.fromkeys(raw.get("ids") or []) if i in ids]
    if len(members) < MIN_MEMBERS:
        return None
    props = []
    for p in raw.get("properties") or []:
        if isinstance(p, dict) and PROP.match(str(p.get("name") or "")) \
                and p.get("type") in BASE_TYPES and p["name"] not in ("label", "summary"):
            props.append({"name": p["name"], "type": p["type"]})
    related = [k for k in dict.fromkeys(raw.get("related_to") or []) if k in LINKABLE]
    draft = {"name": name, "label": clip(str(raw.get("label") or name), 12),
             "hint": clip(str(raw.get("hint") or ""), 80), "properties": props[:MAX_PROPERTIES],
             "relations": [{"name": "concerns", "from": name, "to": k.capitalize()}
                           for k in related],
             "members": members}
    try:                                     # it must still be one ontology CΩ accepts
        extend(mem.schema, _with(ext, draft), twin_id=twin_id)
    except (OntologyLoadError, ValueError, KeyError):
        return None
    return draft


def _with(ext: dict[str, Any], draft: Row) -> dict[str, Any]:
    return {
        "version": int(ext.get("version") or 0) + 1,
        "types": [*ext.get("types", []),
                  {"name": draft["name"], "label": draft["label"],
                   "hint": f"{draft['label']}：{draft['hint']}" if draft["hint"]
                   else draft["label"], "properties": draft["properties"]}],
        "relations": [*ext.get("relations", []), *draft["relations"]],
    }


def proposals(mem: Any, twin_id: str) -> dict[str, Any]:
    items, ext = _state(mem, twin_id)
    out = []
    for p in items:
        members = [mem.store.get_node(m) for m in p.get("members", [])]
        out.append({**p, "member_labels": [m["label"] for m in members if m]})
    return {"proposals": list(reversed(out)), "types": ext.get("types", []),
            "ontology_version": mem.schema_for(twin_id).version}


def decide(mem: Any, twin_id: str, proposal_id: str, action: str, *,
           by_owner: bool = True) -> Row:
    """accept | reject. Only the owner: the ontology forbids the twin extending its own sea."""
    if not by_owner:
        raise PermissionError(mem.schema.forbids("extend_sea") or "forbidden")
    items, ext = _state(mem, twin_id)
    draft = next((p for p in items if p["id"] == proposal_id), None)
    if draft is None:
        raise LookupError(proposal_id)
    if draft["status"] != "draft":
        raise ValueError(f"already {draft['status']}")
    at = mem.now()
    if action == "reject":
        draft.update(status="rejected", decided_at=at.isoformat())
        mem.store.put_state(twin_id, "type_proposals", items)
        return draft
    if action != "accept":
        raise ValueError(action)
    new_ext = _with(ext, draft)
    extend(mem.schema, new_ext, twin_id=twin_id)          # raises if it no longer loads
    mem.store.put_state(twin_id, "ontology_ext", new_ext)
    version = mem.schema_for(twin_id).version
    kind = draft["name"].lower()
    moved = 0
    for node_id in draft["members"]:
        node = mem.store.get_node(node_id)
        if node is None or node["twin_id"] != twin_id or node.get("superseded_by"):
            continue
        node["attrs"]["previous_kind"] = node["kind"]
        node["kind"] = kind
        node["ontology_version"] = version
        node["updated_at"] = at
        mem.store.put_node(node)
        moved += 1
    draft.update(status="accepted", decided_at=at.isoformat(), moved=moved,
                 ontology_version=version)
    mem.store.put_state(twin_id, "type_proposals", items)
    return draft
