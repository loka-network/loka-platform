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

from .text import t

#: The four axes. Each is a real tension rather than a preference: both sides are defensible,
#: which is what keeps the answers honest. Keyed by axis so a future bank can rotate questions
#: without invalidating stored answers.
DILEMMAS: list[dict[str, Any]] = t("registration.dilemmas")

#: One role per side. ``loud_when`` is what makes a role usable in a question: it tells the
#: model when this voice is the one talking, which is the whole of what a role is for.
ROLE_BY_CHOICE: dict[str, dict[str, str]] = t("registration.role_by_choice")

#: The one role that is in every ontology regardless of what the user answered. The product
#: exists to say the sentence its user is least able to say to themselves, and on the sunk-cost
#: axis that sentence is "stop". A twin assembled only from the sides someone already leans to
#: would agree with them on every call, which is a mirror and not a second opinion.
ALWAYS_PRESENT = "stop"

#: Phrasing differs by what they answered, because the same role means something different
#: depending on whether it is their instinct or the one they override.
SUPPRESSED_LOUD_WHEN: str = t("registration.suppressed_loud_when")

AGE_BANDS: list[str] = t("registration.age_bands")
YEARS_BANDS: list[str] = t("registration.years_bands")

#: Offered as chips under a free-text field, never as a closed list. "ML researcher" covers
#: someone doing LLM inference, someone doing protein folding and someone doing neither, and a
#: twin that files its user under the wrong heading on screen one has already lost them.
FIELD_SUGGESTIONS: list[str] = t("registration.field_suggestions")

#: The scopes a twin may one day ask for, and the things it will never do. Shown at
#: registration as a statement rather than as a form: the first thing worth telling someone
#: about a twin is what it cannot do, and none of it is theirs to decide here — granting a
#: scope is a separate act, at the moment the twin needs it, one at a time.
MAY_REQUEST: list[dict[str, str]] = t("permissions.may_request")
NEVER: list[dict[str, str]] = t("permissions.never")


def default_permissions(note: str | None = None) -> dict[str, Any]:
    """The permission block a new twin starts with.

    ``granted`` is empty and this is the only place that fact is asserted. The whitepaper is
    explicit that registering opens no data, so a registration that granted anything — even
    something harmless, even by default — would break the one promise made on that screen.
    """
    return {
        "may_request": [item["id"] for item in MAY_REQUEST],
        "granted": [],
        "never": [item["id"] for item in NEVER],
        # Free text, kept and never parsed. It cannot be enforced — code cannot tell whether
        # an action counts as "touching my API keys" — so it is stored for a human to read
        # before the execution system is ever switched on, and labelled that way to the user.
        "user_notes": [note.strip()] if note and note.strip() else [],
    }


#: How each answer reads as a habit rather than as an option echoed back. The model is given
#: the question and the answer in full; the user is shown these, because a line restating the
#: question it answers is a form repeating itself, not a sentence about them.
LEANING_PHRASE: dict[str, str] = t("registration.leaning_phrase")


def _who(profile: dict[str, Any]) -> str:
    """The facts, in one clause. Shorter when fields were skipped, which is the normal case."""
    bits: list[str] = []
    if profile.get("about"):
        bits.append(str(profile["about"]).strip())
    if profile.get("years_in_field"):
        bits.append(t("registration.heard.years", years=profile["years_in_field"]))
    if profile.get("background"):
        bits.append(str(profile["background"]).strip())
    if profile.get("age_band"):
        bits.append(f"{profile['age_band']}")
    joiner = t("registration.heard.join")
    return joiner.join(bits) + "。" if bits else ""


def resident_context(profile: dict[str, Any]) -> str:
    """The paragraph prepended to X on every judgment.

    Written for the model, which is why the dilemmas appear in full here: the question carries
    what the answer was a choice *between*, and the chosen label alone could mean anything.
    The user is shown ``heard`` instead, which says the same thing in fewer words and reads
    like a person wrote it.

    Assembled from whatever was given and silently shorter when fields were skipped, because
    every one of them is optional and a registration that can be abandoned halfway is worth
    more than a complete profile nobody finished.
    """
    leanings = [
        t("registration.resident.leaning",
          question=d["text"], answer=_label(d["id"], profile))
        for d in DILEMMAS
        if _choice(d["id"], profile)
    ]
    lean = ""
    if leanings:
        lean = (t("registration.resident.leaning_lead")
                + t("registration.resident.leaning_join").join(leanings) + "。")
    current = ""
    if profile.get("current_thing"):
        current = t("registration.resident.current",
                    thing=str(profile["current_thing"]).strip())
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
        lines.append(t("registration.heard.doing",
                       phrases=t("registration.heard.join").join(phrases)))
    if profile.get("current_thing"):
        lines.append(t("registration.heard.current",
                       thing=str(profile["current_thing"]).strip()))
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
RULE_BANK: list[dict[str, Any]] = t("registration.rule_bank")


def rules_for(roles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rules whose target role this person actually has."""
    have = {r["id"] for r in roles}
    return [
        rule for rule in RULE_BANK
        if str(rule["then"]).removeprefix("raise_role:") in have
    ]


# ════════════════════════════════ reading what they wrote ═══════════════════════════════

_EXTRACT_SYSTEM = t("prompts.extract.system")

_EXTRACT_USER = t("prompts.extract.user")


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
        current = t("registration.resident.current_for_model",
                    thing=str(profile["current_thing"]).strip())

    reply = backend.complete(
        _EXTRACT_SYSTEM,
        _EXTRACT_USER.format(
            who=who or t("registration.resident.none_said"),
            leanings=leanings or t("registration.resident.none_answered"),
            current=current,
        ),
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


# ═══════════════════════════════ when not to disturb ════════════════════════════════════


def parse_quiet_hours(backend: Any, text: str | None) -> list[dict[str, Any]]:
    """Turn a sentence into windows: "no evenings, Wednesday afternoons I am in a meeting".

    Asked as a sentence rather than as two time pickers because what people mean is rarely one
    range: it is a night, plus a standing meeting, plus lunch. A picker makes them express that
    as three widgets or give up and express none of it.

    Nothing parseable means no windows, which means no restriction. That is the honest failure:
    a twin that fell silent because it could not read a sentence would look broken, and the
    caller shows the user what was understood so a wrong reading is visible immediately rather
    than as weeks of unexplained quiet.
    """
    if not text or not text.strip():
        return []
    reply = backend.complete(t("prompts.quiet.system"),
                             t("prompts.quiet.user", text=text.strip()))
    if reply is None:
        return []
    raw, _, _ = reply
    return _validate_windows(_parse_json_array(raw))


def _parse_json_array(text: str) -> list[Any]:
    import json

    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _validate_windows(raw: list[Any]) -> list[dict[str, Any]]:
    """Keep the windows that are real times; drop the rest rather than the lot.

    Per-window rather than all-or-nothing: someone who wrote three sentences and had two read
    correctly is better served by two working windows than by none, and the one that was
    dropped shows up as missing from what we tell them we understood.
    """
    out: list[dict[str, Any]] = []
    for item in raw[:8]:
        if not isinstance(item, dict):
            continue
        start, end = item.get("from"), item.get("to")
        if not (_is_hhmm(start) and _is_hhmm(end)) or start == end:
            continue
        days = item.get("days")
        if isinstance(days, list):
            days = sorted({int(d) for d in days if isinstance(d, int) and 1 <= d <= 7})
        if not days:
            days = [1, 2, 3, 4, 5, 6, 7]
        out.append({"from": start, "to": end, "days": days})
    return out


def _is_hhmm(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 5 or value[2] != ":":
        return False
    try:
        hours, minutes = int(value[:2]), int(value[3:])
    except ValueError:
        return False
    return 0 <= hours < 24 and 0 <= minutes < 60


def describe_quiet(windows: list[dict[str, Any]]) -> str:
    """What we understood, in their words, so a misreading is caught on the spot."""
    if not windows:
        return t("registration.quiet_none")
    names = t("registration.weekdays")
    parts = []
    for window in windows:
        days = window.get("days") or []
        label = (t("registration.quiet_everyday") if len(days) == 7
                 else "".join(names[d - 1] for d in days) + " ")
        parts.append(t("registration.quiet_window", days=label,
                       start=window["from"], end=window["to"]))
    return t("registration.quiet_join").join(parts)


def retelling(profile: dict[str, Any], roles: list[dict[str, Any]]) -> dict[str, Any]:
    """The last registration screen, as data.

    Facts first and the inference after, in that order and labelled as two things. Repeating
    back what someone just said is what earns the right to then tell them something about
    themselves; leading with the four roles reads as a horoscope.
    """
    return {
        "heard": heard(profile),
        "roles": roles,
        "promise": t("registration.promise"),
    }
