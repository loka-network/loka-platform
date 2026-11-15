"""Composing the questions — the join between a person's ontology and the model.

The model is never asked an open question about someone. It is asked a fixed set of questions
whose options came from somewhere nameable, and every question carries the row of the ontology
that produced it. That `from` field is not decoration: it is what lets the twin say "by the rule
you set yourself" and be telling the truth, and it is what makes editing a role change what gets
asked rather than change nothing visible.

Options come from exactly three places, and which one a question drew from decides what happens
to the answer afterwards:

    ① the roles in this person's ontology   — the user owns these; editing a role moves the option
    ② a fixed product bank                  — the same for everyone, held in code, not editable
    ③ the model's own proposal              — open questions with no enumerable option set

Only ③ feeds back: an option the model keeps inventing, and keeps choosing, is a part of the
person the ontology does not name yet, and after enough hits the twin asks whether to write it
down. That is the whole mechanism by which an ontology grows, and the user never sees a form.

Every closed question gets an abstain option appended. The document this follows is explicit
that a closed set without one forces a wrong answer out of the model; in a product whose only
asset is a trustworthy confidence number, a forced answer is worse than no answer.
"""

from __future__ import annotations

from typing import Any, Literal

from .text import t

Source = Literal["roles", "rule", "bank", "model"]

#: The option every closed question ends with. Worded in the person's own register rather than
#: as "abstain", because this string is shown to the user when the twin explains its reasoning,
#: which is also why it lives in the locale bundle and not here.
ABSTAIN: str = t("abstain")

#: The two sides of a rule's own yes/no question. Also content: a rule asks "has this been
#: going on for more than a fortnight", and the answer has to be worded in the language the
#: question was.
YES: str = t("yes_no.yes")
NO: str = t("yes_no.no")

#: Source ② — the product's own questions. The same for every user and deliberately not in the
#: ontology: these are how the system decides whether to speak at all, and a user who could
#: delete them could delete the twin's restraint without being told that is what they did.
#: The one question a twin exists to answer, when nothing better is known about the person.
#: Extracted from what they wrote at registration where a model is configured — a founder
#: deciding whether to ship and a trader deciding whether to add are not asking this, and a
#: record filed under someone else's domain cannot be read back as a standing in anything.
#: ``conclusion`` is the sentence for the ``no`` answer, because the uncomfortable half is the
#: half worth interrupting someone over.
DEFAULT_CORE: dict[str, str] = dict(t("core"))


def core_of(ontology: dict[str, Any]) -> dict[str, str]:
    """This person's core question, falling back field by field rather than all or nothing."""
    return {**DEFAULT_CORE, **{k: v for k, v in (ontology.get("core") or {}).items() if v}}


BANK: dict[str, dict[str, Any]] = {
    # An ordered scale run through the Choice decoder, which is what the model will have
    # first. The order is carried so that a later ordinal head can use it without the stored
    # questions changing shape.
    "worth": {"type": "score", **t("bank.worth")},
    "horizon": {"type": "choice", **t("bank.horizon")},
}

#: Source ③ — questions with no enumerable options, answered in two passes: the model proposes
#: candidates, then chooses among its own. The Hybrid mode of the model design.
OPEN: dict[str, dict[str, Any]] = {
    "avoiding": {"type": "open_choice", **t("open.avoiding")},
    # The claim about *this* situation. Without it a twin has exactly one thing it can ever
    # say — the core sentence it extracted at registration — and every message only re-scores
    # that one sentence, which on screen reads as a fortune cookie: the same advice, a
    # different number. Asking the model to write candidate claims about what was actually
    # said, and then to pick among its own, is the Hybrid mode the model design calls for, and
    # it is the difference between answering someone and reciting at them.
    "claim": {"type": "open_choice", **t("open.claim")},
}


class Question(dict[str, Any]):
    """A composed question. A plain dict so it stores and serialises without translation."""


def _role_options(roles: list[dict[str, Any]]) -> list[str]:
    """One option per role, worded as that role's position rather than as its name.

    A model asked to choose between "explorer" and "skeptic" is choosing between two labels it
    has to interpret; asked to choose between two positions stated in the same terms as the
    context it is choosing between things it can read. The second is the question we mean.
    """
    return [str(r.get("stance") or r.get("label") or r["id"]) for r in roles]


def compose(
    ontology: dict[str, Any],
    features: dict[str, Any] | None = None,
    *,
    include_open: bool = True,
    about_what_they_said: bool = False,
) -> list[Question]:
    """The questions to ask about one moment, given this person's ontology.

    ``features`` are the counts the observer computed on device. They are not used to answer
    anything here — they are used to decide which rules are even worth testing, so that a twin
    with twenty rules does not ask twenty questions about a two-minute event.
    """
    features = features or {}
    roles: list[dict[str, Any]] = list(ontology.get("roles") or [])
    rules: list[dict[str, Any]] = list(ontology.get("rules") or [])
    questions: list[Question] = []

    # ① Each rule the user set themselves becomes a question about whether it has triggered.
    #    The twin cannot know; that is the point of asking.
    for rule in rules:
        check = rule.get("check") or {}
        text = check.get("question")
        if not text:
            continue
        questions.append(
            Question(
                id=f"rule_{rule['id']}",
                type="choice",
                text=text,
                options=[YES, NO, ABSTAIN],
                source="rule",
                from_=f"rule:{rule['id']}",
                then=rule.get("then"),
                rule_text=rule.get("text"),
            )
        )

    # ② The roles, as one question about which position wins. This is the question whose
    #    options a user changes by editing themselves, and the only one that does.
    if len(roles) >= 2:
        questions.append(
            Question(
                id="why",
                type="choice",
                text=t("roles_question.text"),
                # The same question addressed to the person rather than about them. The model
                # is told about someone in the third person because that is how the context
                # reads; a learning ask puts this on screen, and the third-person wording shown
                # to the person it is about is the system talking past them.
                asked_as=t("roles_question.asked_as"),
                options=[*_role_options(roles), ABSTAIN],
                option_role_ids=[r["id"] for r in roles],
                source="roles",
                from_="roles:" + ",".join(r["id"] for r in roles),
            )
        )

    # ③ The question this twin is for, then the product's own.
    core = core_of(ontology)
    questions.append(
        Question(
            id="useful",
            type="choice",
            text=core["question"],
            options=[core["yes"], core["no"], ABSTAIN],
            source="core",
            from_="core",
        )
    )
    for qid in ("worth",):
        spec = BANK[qid]
        questions.append(
            Question(
                id=qid,
                type="score",
                text=spec["text"],
                options=[*spec["levels"], ABSTAIN],
                ordered=len(spec["levels"]),
                source="bank",
                from_="bank",
            )
        )

    # ④ When the situation is something they just told it, the claim is about that and not
    #    about the standing question. Two passes, so it costs a call; worth it because this is
    #    the only question whose answer is a sentence about what actually happened.
    if include_open and about_what_they_said:
        spec = OPEN["claim"]
        questions.append(
            Question(
                id="claim",
                type="open_choice",
                text=spec["text"],
                propose=spec["propose"],
                options=None,          # filled by the model's first pass
                source="model",
                from_="model",
            )
        )

    # ⑤ One more open question, only when there is enough going on to be worth two passes.
    if include_open and features.get("edits_today", 0) >= 3:
        spec = OPEN["avoiding"]
        questions.append(
            Question(
                id="avoiding",
                type="open_choice",
                text=spec["text"],
                propose=spec["propose"],
                options=None,          # filled by the model's first pass
                source="model",
                from_="model",
            )
        )

    return questions


def domain_of(ontology: dict[str, Any]) -> str:
    """Which domain this judgment counts towards.

    Calibration is per domain and never global, because "it is right 70% of the time" across
    unrelated kinds of question is a number with no referent — and because a twin qualifies to
    advise in a domain, not in general.

    This twin has one domain, and it is the one read off this person at registration. It used
    to depend on which questions this particular turn happened to compose -- the core domain
    when the core question was among them, a generic one otherwise -- which split one
    conversation across two ledgers for a reason the person could not see. Which questions got
    asked is a property of the turn; what the twin is being judged on is a property of the twin.
    """
    domain = str(core_of(ontology).get("domain") or "").strip()
    return domain or str(ontology.get("default_domain") or t("fallback_domain"))


def conclusion_from(
    questions: list[Question], results: dict[str, Any], ontology: dict[str, Any]
) -> tuple[str, float, str | None]:
    """The sentence the twin would stand behind, its confidence, and which rule drove it.

    One question's answer, never an assembly of several, because a judgment has to be a single
    falsifiable claim with a date on it. "He is avoiding something and it has been three weeks
    and it is probably not worth interrupting" cannot be settled; "this will not be used" can.
    """
    core = core_of(ontology)
    useful = results.get("useful") or {}
    probs: dict[str, float] = useful.get("probabilities") or {}
    p_not_used = float(probs.get(core["no"], 0.0))

    # A claim written about this situation outranks the standing question, because the standing
    # question has one answer and this one is about what just happened. ABSTAIN means the model
    # could not find anything falsifiable to say about it, and then the core sentence — stale as
    # it is — is still a claim that can be settled, which an abstention is not.
    claim = results.get("claim") or {}
    chosen = str(claim.get("selected") or "").strip()
    if chosen and chosen != ABSTAIN:
        confidence = float((claim.get("probabilities") or {}).get(chosen, 0.0))
        return chosen, confidence, _triggered_rule(questions, results)
    return core["conclusion"], p_not_used, _triggered_rule(questions, results)


def _triggered_rule(questions: list[Question], results: dict[str, Any]) -> str | None:
    """Which of the person's own rules fired, if any. Their words, not ours."""
    for q in questions:
        if q.get("source") != "rule":
            continue
        rule_probs = (results.get(q["id"]) or {}).get("probabilities") or {}
        if float(rule_probs.get(YES, 0.0)) >= 0.75:
            return str(q.get("from_", "")).removeprefix("rule:")
    return None
