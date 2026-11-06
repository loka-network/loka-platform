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
