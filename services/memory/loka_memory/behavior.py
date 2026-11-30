"""Private observations about how the owner feels, communicates, or acts."""

from datetime import datetime, timedelta

from .nodes import add_evidence, find, link, new_node
from .text import clip, norm_label, quote_in, tokens

KINDS = ("mood", "preference", "habit", "decisiontrait")
SHORT_LIVED = timedelta(hours=8)
FIELDS = ("kind", "label", "summary", "scope", "trigger", "response", "exception", "quote")
GUIDE = """
personality 用于本人明确表达的个人特征，先区分本人、他人、假设和引用：
- mood：本人当下的情绪或精力，label 写情绪，trigger 写原因（如有）。
- preference：本人明确表达的持续偏好。临时指令不记。label 用稳定主题（如「发布评审顺序」），response 写偏好的做法。
- habit：本人明确说通常或反复做的事，trigger 写何时，response 写怎么做。
- decisiontrait：本人明确描述自己通常怎样取舍或应对，trigger 写条件，response 写选择；不要诊断、打分或由单次事件推断。
- scope 写适用场景（没有写空字符串）；exception 写本人明确说的例外。
- 逐字引用能支持这项结论的一段原话；没有证据就输出空数组。
"""


def checked(items, text):
    result = []
    seen = set()
    for raw in items if isinstance(items, list) else ():
        if not isinstance(raw, dict):
            continue
        item = {field: clip(raw[field], 240) if isinstance(raw.get(field), str) else ""
                for field in FIELDS}
        kind, label = item["kind"], item["label"]
        quote = quote_in(item["quote"], text)
        key = (kind, norm_label(label), norm_label(item["scope"]))
        if (kind not in KINDS or not label or not quote or key in seen
                or (kind != "mood" and not item["response"])):
            continue
        seen.add(key)
        result.append({**item, "quote": quote})
    return result


def write(mem, twin_id, record, item):
    kind = item["kind"]
    slot = f"{kind}:{norm_label(item['label'])}:{norm_label(item['scope'])}"
    if kind == "mood":
        slot = "mood:current"
    current = next((node for node in mem.store.list_nodes(twin_id, kinds=(kind,))
                    if node.get("slot_key") == slot and not node.get("superseded_by")), None)
    at = record["said_at"]
    if current:
        evidence = mem.store.list_evidence(current["node_id"])
        if any(e.get("record_id") == record["record_id"] for e in evidence):
            return None
        if current.get("sealed") or at <= current["updated_at"]:
            return None
    attrs = {"scope": item["scope"], "trigger": item["trigger"], "response": item["response"],
             "exception": item["exception"], "privacy": 1.0}
    if kind == "mood":
        attrs["expires_at"] = (at + SHORT_LIVED).isoformat()
    elif current and current["state"] == "active" and all(
        current["attrs"].get(key) == value for key, value in attrs.items()
    ):
        current["updated_at"] = at
        mem.store.put_node(current)
        add_evidence(mem.store, current, level="quote", quote=item["quote"],
                     record_id=record["record_id"])
        return None
    node = new_node(twin_id, kind, item["label"], summary=item["summary"],
                    ontology_version=mem.schema_for(twin_id).version, at=at, origin="owner_said",
                    state="active", q=0.85, attrs=attrs, slot_key=slot,
                    version=current["version"] + 1 if current else 1)
    if current:
        node["attrs"]["supersedes"] = current["node_id"]
        current.update(state="archived", superseded_by=node["node_id"])
        mem.store.put_node(current)
    mem.store.put_node(node)
    add_evidence(mem.store, node, level="quote", quote=item["quote"], record_id=record["record_id"])
    return node


def current(node, at):
    if node["kind"] != "mood":
        return True
    expires = node["attrs"].get("expires_at")
    return bool(expires and datetime.fromisoformat(expires) > at)


def guidance(mem, twin_id, query):
    query_terms = set(tokens(query))
    result = []
    for node in mem.store.list_nodes(twin_id, kinds=KINDS, states=("active",)):
        if node.get("sealed") or node.get("superseded_by") or not current(node, mem.now()):
            continue
        attrs = node["attrs"]
        scope = attrs.get("scope") or ""
        trigger = attrs.get("trigger") or ""
        if node["kind"] == "mood" or not (scope or trigger) or query_terms.intersection(
            tokens(f"{scope} {trigger} {node['label']}")
        ):
            result.append({key: attrs.get(key) for key in ("scope", "trigger", "response", "exception")}
                          | {"kind": node["kind"], "label": node["label"], "node_id": node["node_id"]})
    return result[-6:]


def propose(mem, twin_id, item, support, at):
    """An inferred pattern stays a candidate until the owner marks it right."""
    kind = item.get("kind")
    label = clip(str(item.get("label") or ""), 60)
    scope = clip(str(item.get("scope") or ""), 120)
    trigger = clip(str(item.get("trigger") or ""), 120)
    response = clip(str(item.get("response") or ""), 120)
    if kind not in ("habit", "decisiontrait") or not all((label, scope, trigger, response)):
        return
    evidence = {}
    scenes = set()
    for node in support:
        for quote in mem.store.list_evidence(node["node_id"]):
            rid = quote.get("record_id")
            record = mem.store.get_record(rid) if rid and rid not in evidence else None
            if record and record["speaker"] == "owner" and record["channel"] == "chat":
                day = record["said_at"].date()
                if day not in scenes and quote.get("quote"):
                    evidence[rid] = quote["quote"]
                    scenes.add(day)
                    break
    if len(evidence) < 3 or find(mem.store, twin_id, kind, label):
        return
    node = new_node(twin_id, kind, label, ontology_version=mem.schema_for(twin_id).version,
                    origin="inferred", state="candidate", at=at,
                    attrs={"scope": scope, "trigger": trigger, "response": response,
                           "privacy": 1.0})
    mem.store.put_node(node)
    for rid, quote in evidence.items():
        add_evidence(mem.store, node, level="inference", quote=quote, record_id=rid)
    for other in support:
        link(mem.store, twin_id, node["node_id"], other["node_id"], "sank_from", weight=0.4)
