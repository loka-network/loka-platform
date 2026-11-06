"""What registration collects, and what it turns into.

Two things come out of signing up, and they are used in completely different places:

    the resident context   a paragraph about this person, prepended to X on every judgment
    the first roles        the options the Choice decoder picks between

The first is why registration asks for facts and not for self-description. In ``M(X,Q,S)→Y_S``
the context is literally text handed to the model on every single call, so a field earns its
place only if it changes an answer. Years in the field does: three months of sunk effort is
ordinary for someone fifteen years in and a trap for someone six months in, and the twin cannot
tell those apart from the files alone. A favourite colour does not.

The second is why the roles come from forced choices rather than an open question. People can
describe what they do; almost nobody can list the drives pulling at them, and an open box asking
them to produces either a blank or a flattering paragraph. Four either/or questions, answered by
tapping, give the same thing without asking anyone to introspect — and they are the same shape
as the judgments the twin will spend its life making, so registration doubles as a preview.

What the dilemmas do *not* do is score anyone. There is no personality type here. The answers
are evidence handed to the model, and the rule-based derivation below is the fallback for when
no model is configured, so that the service never refuses a registration for want of an API key.
"""

from __future__ import annotations

from typing import Any

#: The four axes. Each is a real tension rather than a preference: both sides are defensible,
#: which is what keeps the answers honest. Keyed by axis so a future bank can rotate questions
#: without invalidating stored answers.
DILEMMAS: list[dict[str, Any]] = [
    {
        "id": "ship_vs_polish",
        "text": "一个东西做到 70 分能上，做到 90 分还要一个月",
        "options": [
            {"id": "ship",   "label": "先上"},
            {"id": "polish", "label": "再打磨"},
        ],
    },
    {
        "id": "finish_vs_stop",
        "text": "做了三个月，发现方向可能错了",
        "options": [
            {"id": "finish", "label": "先做完再说"},
            {"id": "stop",   "label": "立刻停"},
        ],
    },
    {
        "id": "hold_vs_explore",
        "text": "手头的事没做完，来了个更有意思的",
        "options": [
            {"id": "hold",    "label": "先做完手头的"},
            {"id": "explore", "label": "去试新的"},
        ],
    },
    {
        "id": "self_vs_others",
        "text": "你觉得对，但没人认同",
        "options": [
            {"id": "self",   "label": "按自己的来"},
            {"id": "others", "label": "再想想"},
        ],
    },
]

#: One role per side. ``loud_when`` is what makes a role usable in a question: it tells the
#: model when this voice is the one talking, which is the whole of what a role is for.
ROLE_BY_CHOICE: dict[str, dict[str, str]] = {
    "ship":    {"id": "shipper",   "label": "想赶紧弄出来的", "stance": "不交付等于零",
                "loud_when": "看到别人先发了"},
    "polish":  {"id": "perfecter", "label": "受不了将就的",   "stance": "这样交出去会丢人",
                "loud_when": "快要收尾的时候"},
    "finish":  {"id": "executor",  "label": "想把手上的做完的", "stance": "不想承认白费",
                "loud_when": "已经投进去之后"},
    "stop":    {"id": "skeptic",   "label": "觉得这事该停了", "stance": "早该停了",
                "loud_when": "投得越多声音越小"},
    "hold":    {"id": "keeper",    "label": "守着手头事的",   "stance": "开的坑得自己填",
                "loud_when": "新机会出现的时候"},
    "explore": {"id": "explorer",  "label": "想试新东西的",   "stance": "还有更好的路",
                "loud_when": "刚看到一个好点子"},
    "self":    {"id": "independent", "label": "只信自己判断的", "stance": "我看得比他们准",
                "loud_when": "被质疑的时候"},
    "others":  {"id": "approval",  "label": "要别人点头的",   "stance": "没人认的东西没用",
                "loud_when": "要对外交代的时候"},
}

#: The one role that is in every ontology regardless of what the user answered. The product
#: exists to say the sentence its user is least able to say to themselves, and on the sunk-cost
#: axis that sentence is "stop". A twin assembled only from the sides someone already leans to
#: would agree with them on every call, which is a mirror and not a second opinion.
ALWAYS_PRESENT = "stop"

#: Phrasing differs by what they answered, because the same role means something different
#: depending on whether it is their instinct or the one they override.
SUPPRESSED_LOUD_WHEN = "你已经投进去很多之后——这个声音你平时听不太见"

AGE_BANDS = ["20s", "30s", "40s", "50+"]
YEARS_BANDS = ["<1年", "1-3年", "3-8年", "8-15年", "15年+"]

#: Offered as chips under a free-text field, never as a closed list. "ML researcher" covers
#: someone doing LLM inference, someone doing protein folding and someone doing neither, and a
#: twin that files its user under the wrong heading on screen one has already lost them.
FIELD_SUGGESTIONS = [
    "做研究", "写代码", "做产品", "创业", "投资交易",
    "做药 / 做科学", "Web3", "读博 / 读书", "运营 / 销售",
]

#: What a twin is forbidden to do, offered pre-ticked. Shown at registration rather than buried
#: in settings because the first thing worth telling someone about a twin is what it cannot do.
OFF_LIMITS_DEFAULTS = ["替我回消息", "对外接单", "动钱"]


#: How each answer reads as a habit rather than as a选项 echoed back. The model is given the
#: question and the answer in full; the user is shown these, because "在「一个东西做到 70 分能
#: 上…」上倾向先上" is a form repeating itself and "先交付再打磨" is a sentence about them.
LEANING_PHRASE: dict[str, str] = {
    "ship":    "先交付再打磨",
    "polish":  "宁可慢也要做干净",
    "finish":  "投进去的东西不太舍得停",
    "stop":    "发现不对就敢立刻停",
    "hold":    "自己开的坑填完才开新的",
    "explore": "看到更对的路会掉头",
    "self":    "以自己的判断为准",
    "others":  "要有人点头才踏实",
}


def _who(profile: dict[str, Any]) -> str:
    """The facts, in one clause. Shorter when fields were skipped, which is the normal case."""
    bits: list[str] = []
    if profile.get("about"):
        bits.append(str(profile["about"]).strip())
    if profile.get("years_in_field"):
        bits.append(f"干这行 {profile['years_in_field']}")
    if profile.get("background"):
        bits.append(str(profile["background"]).strip())
    if profile.get("age_band"):
        bits.append(f"{profile['age_band']}")
    return "，".join(bits) + "。" if bits else ""


def resident_context(profile: dict[str, Any]) -> str:
    """The paragraph prepended to X on every judgment.

    Written for the model, which is why the dilemmas appear in full here: the question carries
    what the answer was a choice *between*, and "先上" without it could mean almost anything.
    The user is shown ``heard`` instead, which says the same thing in fewer words and reads
    like a person wrote it.

    Assembled from whatever was given and silently shorter when fields were skipped, because
    every one of them is optional and a registration that can be abandoned halfway is worth
    more than a complete profile nobody finished.
    """
    leanings = [
        f"在「{d['text']}」上选了{_label(d['id'], profile)}"
        for d in DILEMMAS
        if _choice(d["id"], profile)
    ]
    lean = "".join(["平时的倾向：", "；".join(leanings), "。"]) if leanings else ""
    current = ""
    if profile.get("current_thing"):
        current = f"手头悬着的事：{str(profile['current_thing']).strip()}。"
    return "".join([_who(profile), lean, current]).strip()


def heard(profile: dict[str, Any]) -> str:
    """The same person, as the twin would repeat them back.

    Three short lines at most. Repeating back what someone just told you is what earns the
    right to then tell them something about themselves, and it only works if it sounds like
    listening rather than like a receipt.
    """
    lines: list[str] = []
    who = _who(profile)
    if who:
        lines.append(who)

    phrases = [
        LEANING_PHRASE[choice]
        for d in DILEMMAS
        if (choice := _choice(d["id"], profile)) in LEANING_PHRASE
    ]
    if phrases:
        lines.append("做事上：" + "，".join(phrases) + "。")
    if profile.get("current_thing"):
        lines.append(f"手头悬着：{str(profile['current_thing']).strip()}")
    return "\n".join(lines)


def _choice(dilemma_id: str, profile: dict[str, Any]) -> str | None:
    return (profile.get("dilemmas") or {}).get(dilemma_id)


def _label(dilemma_id: str, profile: dict[str, Any]) -> str:
    chosen = _choice(dilemma_id, profile)
    for dilemma in DILEMMAS:
        if dilemma["id"] == dilemma_id:
            for option in dilemma["options"]:
                if option["id"] == chosen:
                    return str(option["label"])
    return str(chosen)


def roles_from_dilemmas(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """The first role set: the sides they lean to, plus the one they do not.

    The rule-based path, used when no model is configured. The model path replaces it with roles
    phrased in this person's own words; this one exists so registration never fails for want of
    an endpoint, and so the service has something defensible to fall back to when the model
    returns nonsense.
    """
    chosen = profile.get("dilemmas") or {}
    roles: list[dict[str, Any]] = []
    seen: set[str] = set()

    for dilemma in DILEMMAS:
        pick = chosen.get(dilemma["id"])
        if dilemma["id"] == "finish_vs_stop":
            # Whatever they answered, the stopping voice goes in — see ALWAYS_PRESENT.
            role = dict(ROLE_BY_CHOICE[ALWAYS_PRESENT])
            if pick == "finish":
                role["loud_when"] = SUPPRESSED_LOUD_WHEN
                role["suppressed"] = True
            roles.append(role)
            seen.add(role["id"])
            continue
        if pick in ROLE_BY_CHOICE and ROLE_BY_CHOICE[pick]["id"] not in seen:
            roles.append(dict(ROLE_BY_CHOICE[pick]))
            seen.add(ROLE_BY_CHOICE[pick]["id"])

    if not roles:  # nothing answered: fall through to a neutral four
        roles = [dict(ROLE_BY_CHOICE[k]) for k in ("explore", "finish", "stop", "others")]
    return roles


#: Candidate rules, each naming the role it amplifies. A rule survives only if that role is in
#: the ontology — a rule pointing at a role nobody has is a question the twin asks every time
#: and can never act on, which is the kind of dead weight that makes a composed question set
#: look arbitrary.
RULE_BANK: list[dict[str, Any]] = [
    {"id": "r1", "text": "投入超过两周，怀疑的声音必须被放大",
     "check": {"question": "这件事投入超过两周了吗？"}, "then": "raise_role:skeptic"},
    {"id": "r2", "text": "临近 deadline 时，要交代的那个声音说了算",
     "check": {"question": "距离 deadline 不到七天了吗？"}, "then": "raise_role:approval"},
    {"id": "r3", "text": "手头还有没填完的坑时，别开新坑",
     "check": {"question": "他手上还有没做完的事吗？"}, "then": "raise_role:keeper"},
]


def rules_for(roles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rules whose target role this person actually has."""
    have = {r["id"] for r in roles}
    return [
        rule for rule in RULE_BANK
        if str(rule["then"]).removeprefix("raise_role:") in have
    ]


# ════════════════════════════════ reading what they wrote ═══════════════════════════════

_EXTRACT_SYSTEM = (
    "你在读一个人对自己的描述，要把它整理成一个结构。只输出 JSON，不要任何解释文字。"
)

_EXTRACT_USER = """这个人说：
{who}

他在几个两难上的选择：
{leanings}

{current}

请整理成这样的 JSON：

{{
  "domain": "他最需要别人帮他判断的那类问题，一句话，不超过十五个字",
  "question": "能把那类问题问成是非题的一句话，不超过二十个字，必须能在事后查证",
  "yes": "直接回答上面那个问题的肯定答案，两到四个字",
  "no": "直接回答上面那个问题的否定答案，两到四个字",
  "conclusion": "当答案是否定的时候，一句直说的话，不超过二十个字",
  "roles": [
    {{"label": "给这股劲儿起个名字，像在说一个人，不超过八个字，例如「该割就得割」",
      "stance": "这股劲儿会对他说的一句话，和 label 不能一样，例如「浮亏40%别硬扛」",
      "loud_when": "什么时候这股劲儿最响，不超过十二个字",
      "stop": false}}
  ]
}}

要求：
- yes 和 no 必须是对 question 的正面和反面回答。比如问「这版架构还值得接着改吗」，
  就答「值得 / 不值得」，不要答成「继续改 / 推倒重来」这种动作
- roles 正好四个
- 其中**正好一个** "stop" 填 true：那是劝他停下、劝他别再投的那个声音。
  哪怕他自己很少这么想，也必须有这一个
- **不要把上面那几个两难的选项原样抄成 label**。那些是我出的通用词，
  你要写的是这个人在他自己那行里会怎么说这股劲儿。
  比如一个做交易的，"去试新的"要写成"手痒想换个币"；
  一个做药的，"先做完手头的"要写成"这个靶点不能半途扔"
- stance 和 loud_when 里要带上他自己提到的东西（他的行当、他手头那件事）
- question 必须是能查证的，不要问"他开心吗"这种"""


def extract_ontology(backend: Any, profile: dict[str, Any]) -> dict[str, Any] | None:
    """Read what they wrote into a domain, a core question and four roles.

    This is the model's job and not a rule's. The dilemmas are our own questions with our own
    options, so mapping them is arithmetic; the sentence someone writes about their work is
    not, and the rule-based path below can only ever answer it with our vocabulary. A twin that
    tells a founder which of their drives wants to finish the paper has given itself away.

    Returns None whenever anything is off — no model, a timeout, unparseable output, a missing
    field, the wrong number of roles. The caller falls back to the rules and records which path
    it took, because a registration that fails because an API was slow is worse than a
    registration answered in our words.
    """
    who = _who(profile).strip()
    leanings = "\n".join(
        f"- 「{d['text']}」→ {_label(d['id'], profile)}"
        for d in DILEMMAS
        if _choice(d["id"], profile)
    )
    if not who and not leanings:
        return None

    current = ""
    if profile.get("current_thing"):
        current = f"他说手头悬着的事是：{str(profile['current_thing']).strip()}"

    reply = backend.complete(
        _EXTRACT_SYSTEM,
        _EXTRACT_USER.format(who=who or "（没说）", leanings=leanings or "（没答）",
                             current=current),
    )
    if reply is None:
        return None
    text, tokens_in, tokens_out = reply

    parsed = _parse_json_object(text)
    validated = _validate_extraction(parsed)
    if validated is None:
        return None
    validated["tokens_in"] = tokens_in
    validated["tokens_out"] = tokens_out
    return validated


def _parse_json_object(text: str) -> dict[str, Any]:
    """The outermost ``{...}``, because models wrap JSON in prose however firmly asked not to."""
    import json

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


#: Longest a field may be before it stops being a label and starts being a paragraph. Generous
#: against the prompt's own limits, because the point is to catch a model that answered with an
#: essay, not to police it by a character.
_MAX_FIELD = 40


def _validate_extraction(parsed: dict[str, Any]) -> dict[str, Any] | None:
    """Everything present, of the right shape, and short enough to be a label.

    Strict on purpose. A half-filled extraction is worse than none: the rule-based path at
    least produces four coherent roles in one voice, whereas three good roles and an empty one
    is what the user sees on the last screen of registration.
    """
    core: dict[str, str] = {}
    for key in ("domain", "question", "yes", "no", "conclusion"):
        value = parsed.get(key)
        if not isinstance(value, str) or not value.strip() or len(value) > _MAX_FIELD:
            return None
        core[key] = value.strip()
    if core["yes"] == core["no"]:
        return None

    raw_roles = parsed.get("roles")
    if not isinstance(raw_roles, list) or len(raw_roles) != 4:
        return None

    roles: list[dict[str, Any]] = []
    stops = 0
    for index, item in enumerate(raw_roles):
        if not isinstance(item, dict):
            return None
        fields: dict[str, Any] = {}
        for key in ("label", "stance", "loud_when"):
            value = item.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > _MAX_FIELD:
                return None
            fields[key] = value.strip()
        # A role whose name and whose argument are the same string is one field, not two: it
        # renders as a line repeating itself on the registration screen, and the model has to
        # be told which it was asked for rather than left to collapse them.
        if fields["label"] == fields["stance"]:
            return None
        # Ids are ours, not the model's: they key the rules and the emergent-role path, and a
        # model-chosen id would change between two runs of the same registration. The stopping
        # voice keeps the id the rules name, so a twin built from someone's own words still
        # amplifies it after a fortnight of sunk effort — the rule this product is for.
        if item.get("stop") is True:
            stops += 1
            fields["id"] = ROLE_BY_CHOICE[ALWAYS_PRESENT]["id"]
        else:
            fields["id"] = f"r{index + 1}"
        roles.append(fields)

    # Exactly one, checked rather than trusted. None means the twin can never say "stop",
    # which is the one sentence it exists to say; more than one means the rules would raise
    # whichever happened to be last.
    if stops != 1:
        return None
    if len({r["label"] for r in roles}) != 4:
        return None
    return {"core": core, "roles": roles}


def retelling(profile: dict[str, Any], roles: list[dict[str, Any]]) -> dict[str, Any]:
    """The last registration screen, as data.

    Facts first and the inference after, in that order and labelled as two things. Repeating
    back what someone just said is what earns the right to then tell them something about
    themselves; leading with the four roles reads as a horoscope.
    """
    return {
        "heard": heard(profile),
        "roles": roles,
        "promise": "这是我现在听到的。接下来我一边看一边学，到攒够数据会回来跟你对一次。",
    }
