"""Reading one thing the owner said into proposals for the sea, and checking every proposal.

One model call per message, asked for a small JSON object. Small on purpose: a 9B model asked
for one flat object with short fields is reliable in a way it is not when asked for a document.

Every proposal is then checked, and the checks are the point of this module:

  * the kind and the relation must be declared in the sea ontology (twin_sea.yaml);
  * every node, fact, event and judgment must carry a quote that is really in the message --
    a line the owner never said is not evidence of anything about them;
  * "我" / "I" resolves to the owner's own node, not to a person called 我.

What is refused is returned with the reason, so a shadow run can measure how often the model
reaches outside the contract before the extractor is allowed to write.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .model import NUM, STR, arr, ask, nullable, obj
from .ontology import SeaSchema
from . import behavior
from .text import clamp, clip, parse_object, quote_in

SELF_WORDS = frozenset({"我", "我自己", "本人", "i", "me", "myself", "user", "用户"})

KIND_HINTS = {
    "person": "某个具体的人（同事、家人、朋友）",
    "project": "在做的项目、产品、公司、长期的事",
    "topic": "关心或经常聊的话题领域",
    "concept": "一个专业词或知识点（比如 PoUW、再质押）",
    "promise": ("答应过的事、约好的事（谁答应谁做什么；"
                "有时间就在 due 写成 YYYY-MM-DD 或 YYYY-MM-DD HH:MM）"),
}

SYSTEM = ("你在帮一个人的 AI 分身整理记忆。只根据这个人自己说的这段话抽取，"
          "绝不推测、绝不补充。只输出 JSON。")

USER = """整理记忆：从下面这段「本人说的话」里抽取值得长期记住的东西。

可用的节点类型（只能用这些）：
{kinds}

可用的关系（只能用这些，src/dst 写节点的 label，本人写「我」）：
{rels}

规则：
- 每一项都必须带 quote：从原话里原样复制的一小段（至少 4 个字），原话里没有的不要写。
- 人名或明确指代一个具体人的称呼单独记为 person，引用包含人名和上下文的完整短语。
- 明确答应或约好的事情记为 promise；带日期的普通计划或已发生的事不因此变成约定。
- facts 是关于某人/某项目的一个属性，比如「我 / 公司 / Loka」。属性名用中文，保留人名、项目名和原话。
- event：这段话里如果有一件具体发生的事才写，否则 null。
- judgment：这段话里如果本人做了一个取舍或决定才写，否则 null。
  label 写选了什么，summary 写为什么。
- significance：这段话对本人有多重要（0~1）；emotion：情绪有多强（0~1）。
- 没有值得记的就返回空列表。
{behavior_guide}

今天是 {today}。「明天」「周五」这类说法请换算成具体日期写进 due。

本人说的话：
{text}

输出格式：
{{"nodes":[{{"kind":"project","label":"…","summary":"…","quote":"…","due":""}}],
 "facts":[{{"subject":"我","attribute":"…","value":"…","quote":"…"}}],
 "links":[{{"src":"我","rel":"works_on","dst":"…"}}],
 "event":null, "judgment":null, "personality":[], "significance":0.3, "emotion":0.1}}"""


def hints_for(schema: SeaSchema) -> dict[str, str]:
    """Kinds the extractor may use, with what each means: the base ones and any this owner
    approved."""
    merged = {**KIND_HINTS, **schema.hints}
    return {k: v for k, v in merged.items() if schema.has_kind(k)}


def prompt(schema: SeaSchema, text: str, today: str = "") -> tuple[str, str]:
    hints = hints_for(schema)
    kinds = "\n".join(f"- {k}：{v}" for k, v in hints.items())
    ok = set(schema.extractable())
    rels = sorted({f"- {r}：{a} → {b}" for r, a, b in schema.extractor_relations()
                   if a in ok and b in ok})
    return SYSTEM, USER.format(kinds=kinds, rels="\n".join(rels), text=clip(text, 1500),
                               today=today or "未知", behavior_guide=behavior.GUIDE)


def reply_schema(schema: SeaSchema) -> dict[str, Any]:
    """The extraction reply's shape, kinds and relations generated from the sea ontology -- the
    server then cannot even emit a kind the ontology does not declare."""
    kinds = [kind for kind in hints_for(schema) if kind not in behavior.KINDS]
    ok = set(schema.extractable())
    rels = sorted({r for r, a, b in schema.extractor_relations() if a in ok and b in ok})
    single = nullable(obj({"label": STR, "summary": STR, "quote": STR}))
    return obj({
        "nodes": arr(obj({"kind": {"type": "string", "enum": kinds}, "label": STR,
                          "summary": STR, "quote": STR, "due": STR})),
        "facts": arr(obj({"subject": STR, "attribute": STR, "value": STR, "quote": STR})),
        "links": arr(obj({"src": STR, "rel": {"type": "string", "enum": rels}, "dst": STR})),
        "event": single, "judgment": single, "significance": NUM, "emotion": NUM,
        "personality": arr(obj({
            **{key: STR for key in behavior.FIELDS},
            "dimension": {"type": "string", "enum": sorted(behavior.VALID_DIMENSIONS)},
        })),
    })


def parse_due(text: str) -> str | None:
    """A date the model wrote, as ISO, or None. Only the two shapes the prompt asks for: a
    date it had to guess the format of is not a date to remind anyone on."""
    text = text.strip()
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M").isoformat(timespec="minutes")
    except ValueError:
        pass
    try:
        return datetime.strptime(text, "%Y-%m-%d").date().isoformat()   # a day, no hour
    except ValueError:
        return None


def is_self(label: str) -> bool:
    return label.strip().lower() in SELF_WORDS


def extract(backend: Any, schema: SeaSchema, text: str,
            today: str = "") -> dict[str, Any] | None:
    """Proposals that passed, and those that did not. None when there is no model answer."""
    system, user = prompt(schema, text, today)
    reply = ask(backend, system, user, reply_schema(schema))
    if not reply:
        return None
    raw = parse_object(reply[0])
    if raw is None:
        return {"nodes": [], "facts": [], "links": [], "event": None, "judgment": None,
                "significance": 0.0, "emotion": 0.0,
                "rejected": [{"what": "reply", "why": "not_json"}],
                "tokens": [reply[1], reply[2]]}
    return {**check(schema, raw, text), "tokens": [reply[1], reply[2]]}


def check(schema: SeaSchema, raw: dict[str, Any], text: str) -> dict[str, Any]:
    rejected: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    kinds_by_label: dict[str, str] = {}

    for item in raw.get("nodes") or []:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        label = clip(str(item.get("label") or ""), 60)
        if not label or is_self(label):
            continue
        if kind not in hints_for(schema) or kind in behavior.KINDS:
            rejected.append({"what": label, "why": "not_in_ontology", "kind": kind})
            continue
        quote = quote_in(str(item.get("quote") or ""), text)
        if quote is None:
            rejected.append({"what": label, "why": "no_quote"})
            continue
        if any(n["label"] == label and n["kind"] == kind for n in nodes):
            continue
        node = {"kind": kind, "label": label,
                "summary": clip(str(item.get("summary") or ""), 200), "quote": quote}
        if kind == "promise":
            node["due"] = parse_due(str(item.get("due") or ""))
        nodes.append(node)
        kinds_by_label[label] = kind

    facts: list[dict[str, Any]] = []
    for item in raw.get("facts") or []:
        if not isinstance(item, dict):
            continue
        subject = clip(str(item.get("subject") or ""), 40)
        attribute = clip(str(item.get("attribute") or ""), 30)
        value = clip(str(item.get("value") or ""), 80)
        if not (subject and attribute and value):
            continue
        quote = quote_in(str(item.get("quote") or ""), text)
        if quote is None:
            rejected.append({"what": f"{subject}/{attribute}", "why": "no_quote"})
            continue
        facts.append({"subject": "我" if is_self(subject) else subject,
                      "attribute": attribute, "value": value, "quote": quote})

    def single(key: str) -> dict[str, Any] | None:
        item = raw.get(key)
        if not isinstance(item, dict) or not item.get("label"):
            return None
        quote = quote_in(str(item.get("quote") or ""), text)
        if quote is None:
            rejected.append({"what": key, "why": "no_quote"})
            return None
        return {"label": clip(str(item["label"]), 60),
                "summary": clip(str(item.get("summary") or ""), 200), "quote": quote}

    event, judgment = single("event"), single("judgment")

    links: list[dict[str, Any]] = []
    for item in raw.get("links") or []:
        if not isinstance(item, dict):
            continue
        src, dst = str(item.get("src") or "").strip(), str(item.get("dst") or "").strip()
        rel = str(item.get("rel") or "").strip()
        src_kind = "person" if is_self(src) else kinds_by_label.get(src)
        dst_kind = "person" if is_self(dst) else kinds_by_label.get(dst)
        if src_kind is None or dst_kind is None:
            rejected.append({"what": f"{src}-{rel}-{dst}", "why": "unknown_end"})
            continue
        if not schema.allows(rel, src_kind, dst_kind):
            rejected.append({"what": f"{src}-{rel}-{dst}", "why": "not_in_ontology"})
            continue
        links.append({"src": "我" if is_self(src) else src, "rel": rel,
                      "dst": "我" if is_self(dst) else dst})

    return {"nodes": nodes, "facts": facts, "links": links, "event": event,
            "judgment": judgment, "significance": clamp(raw.get("significance", 0.3)),
            "emotion": clamp(raw.get("emotion", 0.0)), "rejected": rejected,
            "personality": [item for item in behavior.checked(raw.get("personality"), text)
                            if schema.has_kind(item["kind"])]}
