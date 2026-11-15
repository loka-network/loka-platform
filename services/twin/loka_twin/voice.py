"""How the twin talks: the model writes the reply, and this module decides what it gets to see.

Everything else in this service is about *what* the twin thinks — composing questions, judging,
sealing, settling. None of that produces a sentence a person would say. The old reply was a
template wrapped around a sealed claim (claim, "is that so?", stake in tenths, due date),
which made every line the same shape whatever was said to it, and made a question like
"what did you mean?" unanswerable, because the model writing the claim never saw the
conversation.

So the two jobs are split:

    the ledger   judges in the background, seals every claim, settles it on the day
    the voice    reads the conversation and answers like someone who knows them

The ledger hands the voice its current claim as a *hint*, not a script: say it in your own
words if it fits, leave it out if it does not. What reaches the screen is what the voice wrote,
and that is what gets recorded as having been said.

A model's first draft is not trusted. It is checked against a table of the phrases that make a
reply read as a machine — customer-service lines, therapy lines, numbered lists, the ledger's
own jargon — and sent back once with the reason. A second miss is trimmed rather than
retried again, and a reply that trims to nothing is None, which the caller answers with the
fixed wording: being spoken to always gets an answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from .text import t

#: How much of the conversation the voice gets. Enough to answer "what did you mean by that",
#: not so much that a 9B model loses the latest line in the middle of the context.
HISTORY_TURNS = 16

#: At most this many chat bubbles per reply. Asked for "one or two, three at most", the 9B
#: model sent three every time, the third usually a question tacked on; so it is enforced here.
MAX_BUBBLES = 2

_THINK = re.compile(r"<think>.*?</think>", re.S)
_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0000FE0F\U0000200D]"
)
_SPEAKER_PREFIX = re.compile(t("voice.speaker_prefix"), re.I)


class Converses(Protocol):
    def converse(
        self, messages: list[dict[str, str]], *, temperature: float = 0.7
    ) -> tuple[str, int, int] | None: ...


# ═══════════════════════════════════════ the prompt ══════════════════════════════════════


def sure_words(confidence: float) -> str:
    """A stated confidence, the way a person would say it rather than as a percentage."""
    for floor, words in t("voice.sure"):
        if confidence >= float(floor):
            return str(words)
    return str(t("voice.sure")[-1][1])


def _now_text(zone: str | None, now: datetime) -> str:
    try:
        local = now.astimezone(ZoneInfo(zone or "UTC"))
    except Exception:
        local = now.astimezone(UTC)
    weekday = t("voice.weekdays")[local.isoweekday() - 1]
    # A part of the day and the hour, not the minute: told "14:59", the model repeats it
    # back, and nobody tells a friend the time to the minute.
    period = next(str(name) for start, name in reversed(t("voice.periods"))
                  if local.hour >= int(start))
    return t("voice.now_format", weekday=weekday, period=period, hour=local.hour % 12 or 12)


def system_prompt(
    *,
    name: str | None,
    who: str,
    roles: Iterable[dict[str, Any]] = (),
    material: str | None = None,
    beliefs: Iterable[tuple[str, float]] = (),
    zone: str | None = None,
    now: datetime | None = None,
) -> str:
    """Who it is talking to, what it already thinks, and how to sound like a person.

    Every section is optional and simply absent when there is nothing in it: a heading over an
    empty list is an instruction to the model to invent something to put under it.
    """
    voices = "".join(
        t("voice.voice_line", label=r.get("label", ""), stance=r.get("stance", ""))
        for r in roles if r.get("label")
    )
    held = "".join(
        t("voice.belief_line", claim=claim, sure=sure_words(conf)) for claim, conf in beliefs
    )
    return t(
        "voice.system",
        name=name or t("voice.you"),
        who=who.strip() or t("voice.who_unknown"),
        voices=(t("voice.voices_lead") + voices) if voices else "",
        material=t("voice.material_lead", summary=material.strip()) if material else "",
        beliefs=(t("voice.beliefs_lead") + held) if held else "",
        now=_now_text(zone, now or datetime.now(UTC)),
    )


def _turns(history: Iterable[tuple[str, str]]) -> list[dict[str, str]]:
    """The conversation as chat messages, consecutive lines from one side merged.

    Merged because the thread legitimately has runs from one side — a reply and then a question
    it asked, three things the person typed before it answered — and some chat templates reject
    two user turns in a row outright.
    """
    out: list[dict[str, str]] = []
    for role, text in list(history)[-HISTORY_TURNS:]:
        text = (text or "").strip()
        if not text:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    return out


# ═══════════════════════════════════════ the check ═══════════════════════════════════════


def problems(text: str) -> list[str]:
    """What in this draft makes it read as a machine, by name. Empty means it can be sent."""
    found: list[str] = []
    for pattern, label in t("voice.banned"):
        if re.search(pattern, text) and label not in found:
            found.append(label)
    if _EMOJI.search(text):
        found.append(t("voice.emoji_label"))
    return found


def clean(text: str) -> str:
    """The parts of a completion that are never meant for the screen."""
    text = _THINK.sub("", text)
    text = text.replace("</think>", "").replace("<think>", "")
    lines = [_SPEAKER_PREFIX.sub("", line).strip() for line in text.strip().splitlines()]
    text = "\n".join(line for line in lines if line)
    return text.strip().strip("\"“”「」").strip()


def _trim(text: str) -> str:
    """Last resort after a rewrite still misses: cut the offending parts instead of asking again."""
    text = _EMOJI.sub("", text)
    text = re.sub(r"\*\*|#{1,6} ", "", text)
    text = re.sub(r"(?m)^\s*(\d+[\.、)]|[-*•·])\s*", "", text)
    kept = [line for line in text.splitlines() if line.strip() and not problems(line)]
    return "\n".join(kept).strip()


def bubbles_all(text: str) -> list[str]:
    """Every paragraph as its own message, uncapped: for its own fixed text, not the model's."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def bubbles(text: str) -> list[str]:
    """Split into chat messages on the line breaks the model was asked to put in."""
    parts = [p.strip() for p in text.splitlines() if p.strip()]
    if len(parts) > MAX_BUBBLES:
        parts = [*parts[: MAX_BUBBLES - 1], "".join(parts[MAX_BUBBLES - 1:])]
    return parts


# ═══════════════════════════════════════ speaking ════════════════════════════════════════


def _asks(text: str) -> bool:
    return text.rstrip().endswith(tuple(t("voice.question_marks")))


def _fewer_questions(parts: list[str], history: list[dict[str, str]]) -> list[str]:
    """Drop a closing question when the last thing it said was a question too.

    Told not to end every reply with a question, it ended nearly every reply with one -- the
    interviewer's habit, and the single most machine-like thing left in how it talked. A
    question after a question is the case that reads worst, so that one is cut outright,
    provided there is something left to say without it.
    """
    last = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    if len(parts) > 1 and _asks(parts[-1]) and _asks(last):
        return parts[:-1]
    return parts


def _speak(backend: Converses, messages: list[dict[str, str]]) -> dict[str, Any] | None:
    tokens_in = tokens_out = 0
    first = backend.converse(messages)
    if first is None:
        return None
    draft, tin, tout = first
    tokens_in, tokens_out = tokens_in + tin, tokens_out + tout
    draft = clean(draft)
    rewritten = False

    found = problems(draft)
    if found or not draft:
        retry = backend.converse([
            *messages,
            {"role": "assistant", "content": draft or "…"},
            {"role": "user", "content": t(
                "voice.retry",
                problems=t("voice.problem_join").join(found) or t("voice.empty_label"),
            )},
        ])
        if retry is not None:
            again, tin, tout = retry
            tokens_in, tokens_out = tokens_in + tin, tokens_out + tout
            again = clean(again)
            if again:
                draft, rewritten = again, True
        if problems(draft):
            draft = _trim(draft)

    parts = _fewer_questions(bubbles(draft), messages)
    if not parts:
        return None
    return {
        "text": "\n".join(parts),
        "bubbles": parts,
        "rewritten": rewritten,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }


def reply(
    backend: Converses,
    *,
    system: str,
    history: Iterable[tuple[str, str]],
    said: str,
    hint: tuple[str, float] | None = None,
) -> dict[str, Any] | None:
    """Answer what they just said. ``hint`` is the ledger's claim about it, if it has one."""
    sys_text = system
    if hint is not None:
        sys_text += "\n\n" + t("voice.hint", claim=hint[0], sure=sure_words(hint[1]))
    messages = [{"role": "system", "content": sys_text}, *_turns(history)]
    if messages[-1:] and messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n" + said
    else:
        messages.append({"role": "user", "content": said})
    return _speak(backend, messages)


def opener(
    backend: Converses,
    *,
    system: str,
    history: Iterable[tuple[str, str]],
    claim: str,
    confidence: float,
    why: str,
) -> dict[str, Any] | None:
    """Start a conversation about a claim it reached on its own."""
    messages = [{"role": "system", "content": system}, *_turns(history)]
    note = t("voice.opener", claim=claim, sure=sure_words(confidence), why=why.strip()[:300])
    if messages[-1:] and messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n" + note
    else:
        messages.append({"role": "user", "content": note})
    return _speak(backend, messages)
