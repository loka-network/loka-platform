"""Whether to say it, how to say it, and sealing it either way.

A twin that thinks forty-eight times a day and says forty-eight things is a notifications
pipeline with a face on it. The restraint is the product, so it is implemented here rather than
left to a frequency setting: the user's dial moves a *threshold*, never a timer, and what comes
out of a threshold is irregular by construction — which is what makes it read as a colleague
noticing something rather than a cron job firing.

Three tiers, and the lowest one is not "do nothing":

    confident   say it plainly
    unsure      ask instead of assert
    below that  hold it — sealed, dated, and settled later like any other

That last tier is the one that matters most. The held-back judgments are the bulk of the record,
they are most of where a new twin's calibration data comes from, and showing their count back to
the user ("today I thought 47 times and said one") is the only way the restraint is visible at
all. A twin whose silence leaves no trace looks the same as a twin that is not running.

A new twin is capped at the middle tier rather than silenced outright — see ``growth`` — so the
tiers describe how it speaks at every age, and nothing here waits on a calendar.

The seal covers every judgment, spoken or not, for the same reason: a record where only the
published guesses were committed in advance is a record of our editorial choices, not of its
judgment.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

from .text import t

Tone = Literal["assert", "ask", "silent"]

#: Say it outright only above this. Set where it is because an assertion that turns out wrong
#: costs more trust than a question that turns out unnecessary.
SPEAK_DIRECT = 0.93
#: Below this it is not worth the interruption, whatever it is.
SPEAK_AS_QUESTION = 0.60

#: The model design's own note on Chinese: the published Chinese accuracy of the judgment model
#: class this follows drops far enough that the same stated confidence means less. Until this
#: twin has its own fitted curve, the thresholds move up rather than the probability moving
#: down — a blunt instrument, but it errs towards silence.
LOCALE_MARGIN = 0.03

#: How long a guess gets before it has to be settled.
DEFAULT_HORIZON_DAYS = 30


def _now() -> datetime:
    return datetime.now(timezone.utc)


def seal(payload: dict[str, Any]) -> tuple[str, str]:
    """A salted commitment to a judgment: ``(hash, salt)``.

    Salted because the commitment is published before the content is: the hash proves the words
    were fixed on the day without revealing them, and the salt is what stops anyone confirming a
    guessed wording by hashing it themselves. Canonical JSON so that the same judgment hashes
    the same way on any machine, in any Python, in any year.
    """
    salt = os.urandom(16).hex()
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      default=str)
    digest = hashlib.sha256((salt + body).encode("utf-8")).hexdigest()
    return digest, salt


def verify_seal(payload: dict[str, Any], salt: str, digest: str) -> bool:
    """Whether a revealed judgment matches the commitment made for it."""
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      default=str)
    return hashlib.sha256((salt + body).encode("utf-8")).hexdigest() == digest


def in_quiet_hours(windows: list[dict[str, str]], zone: str, moment: datetime) -> bool:
    """Whether now falls inside one of the user's do-not-disturb windows.

    Compared as local wall-clock rather than as instants, because "do not wake me at night"
    has to keep meaning that after the clocks change and after they fly somewhere. A window
    whose end is at or before its start wraps past midnight, which is what almost every real
    one does.

    An unknown zone is treated as UTC rather than raising: the cost of a misread window is one
    badly timed sentence, and the cost of raising here is a judgment lost entirely.
    """
    if not windows:
        return False
    try:
        local = moment.astimezone(ZoneInfo(zone))
    except Exception:
        local = moment.astimezone(timezone.utc)
    now = local.hour * 60 + local.minute

    for window in windows:
        try:
            start = _minutes(window["from"])
            end = _minutes(window["to"])
        except (KeyError, TypeError, ValueError):
            continue              # a malformed window is ignored, not fatal
        if start == end:
            continue              # a zero-length window silences nothing

        # Which day a wrapping window belongs to is the day it *started*: "Wednesday
        # afternoon" running to 18:00 is Wednesday, and 01:00 inside a 22:00-09:00 Tuesday
        # window is still Tuesday's night.
        days = window.get("days")
        # Start inclusive, end exclusive. "From ten at night" includes ten o'clock, and
        # "until nine" means nine is when it may speak again.
        if start < end:
            inside, day = start <= now < end, local.isoweekday()
        else:
            after_midnight = now < end
            inside = now >= start or after_midnight
            day = (local - timedelta(days=1)).isoweekday() if after_midnight \
                else local.isoweekday()
        if not inside:
            continue
        if isinstance(days, list) and days and day not in days:
            continue
        return True
    return False


def _minutes(hhmm: str) -> int:
    hours, _, mins = hhmm.partition(":")
    value = int(hours) * 60 + int(mins)
    if not 0 <= value < 24 * 60:
        raise ValueError(hhmm)
    return value


def decide_tone(
    confidence: float,
    *,
    can_assert: bool,
    spoken_today: int,
    daily_cap: int,
    calibrated: bool,
    worth_speaking: float,
    quiet: bool = False,
    invited: bool = False,
) -> tuple[Tone, str]:
    """The tone, and the reason — which is shown to the user, not only logged.

    The reason is part of the contract. "I held this back because I had already interrupted you
    three times" is a sentence that makes the silence legible; a twin that simply goes quiet is
    indistinguishable from one that has crashed.

    ``quiet`` is the user's own do-not-disturb window and comes first, before even the fuse:
    it is the one gate here that is their decision rather than the twin's, and a twin that
    talked through it because it was very sure would be the exact failure the restraint is
    for. Held, not dropped — the judgment is sealed and settled like any other, and the main
    screen shows it when they next open the app rather than pushing at the window's end.

    ``can_assert`` is false for a twin too new to have been right or wrong often enough for a
    claim to mean anything. It caps the tone at a question rather than silencing it: the old
    design held a new twin quiet for a fortnight, which left the user with an empty screen and
    threw away the period when asking teaches it the most.
    """
    # Every gate below is about *starting* a conversation. When the person has just said
    # something to it, none of them applies: being asked a question and going quiet is not
    # restraint, it is rudeness, and a twin that does it once will not be asked again.
    if not invited:
        if quiet:
            return "silent", t("tone.quiet_hours")
        if spoken_today >= daily_cap:
            # A cap of zero is a setting, not an edge case: "record everything, say nothing"
            # is a thing people ask for, and it should read back as their own choice rather
            # than as the twin having run out of turns.
            if daily_cap <= 0:
                return "silent", t("tone.cap_zero")
            return "silent", t("tone.cap_reached", spoken=spoken_today)
        if worth_speaking < 0.5:
            return "silent", t("tone.not_worth")

    margin = 0.0 if calibrated else LOCALE_MARGIN
    if confidence >= SPEAK_DIRECT + margin:
        return (("assert", t("tone.confident")) if can_assert
                else ("ask", t("tone.too_new")))
    if confidence >= SPEAK_AS_QUESTION + margin:
        return "ask", t("tone.unsure")
    # Below the bar and unprompted, it says nothing. Below the bar but asked, it answers and
    # says how little it has — which is a reply, and an honest one.
    return ("ask", t("tone.answering_unsure")) if invited else ("silent", t("tone.below_bar"))


def utterance(
    *,
    tone: Tone,
    conclusion: str,
    confidence: float,
    rule_text: str | None,
    basis: str | None,
    due_at: datetime,
    calibrated: bool,
    repeating: bool = False,
    said_recently: tuple[str, ...] = (),
) -> str:
    """The sentence itself.

    Three things are in it when they exist, because each one is doing a job: the rule, so the
    user hears their own words and not the system's; the basis, so the claim is checkable
    rather than asserted; and the date, because a guess with a settlement day on it is the only
    kind that can ever be wrong out loud.

    Each of those is also a fixed string, and saying all of them on every message turned a
    judgment into a form: three replies in a row shared sixty of their eighty characters, and
    what was actually different — the claim — was the part nobody could find. ``said_recently``
    is what this twin actually put on screen lately, and a part already in there is dropped.
    Matching against the sentences themselves rather than against a set of flags means there is
    one place a part can be named, which is the template it comes from.

    The claim, the stake and the date are in every message regardless, because those three are
    what make it a judgment rather than a remark.
    """
    # The conclusion is a sentence the model wrote, so it may or may not end in a full stop,
    # while every template here continues it rather than following it. Trimming the terminator
    # keeps the seam invisible instead of leaving a stop butted against a comma on screen.
    # Which characters end a sentence is a property of the language, so the set lives with it.
    conclusion = conclusion.rstrip().rstrip(t("utterance.sentence_enders"))

    # A twin tracks one question, so its claim is the same claim every time — which is the
    # point, and is also why saying the whole sentence twice in an hour reads as a fault. When
    # it has just said this and nothing has moved, it says that instead: shorter, and true.
    if repeating:
        tenths = int(round(confidence * 10))
        digits = t("utterance.tenths_digits")
        stake = t("utterance.stake", tenths=digits[10 - tenths] if 1 <= tenths <= 10 else "")
        return t("utterance.unchanged", conclusion=conclusion, stake=stake)

    def fresh(part: str) -> bool:
        return not any(part in spoken for spoken in said_recently)

    parts: list[str] = []
    # Quoting someone's own rule back at them lands once. By the third message in an hour it is
    # a letterhead, and it pushes the claim into the middle of the sentence.
    if rule_text:
        prefix = t("utterance.by_your_own_rule", rule=rule_text)
        if fresh(prefix):
            parts.append(prefix)

    tenths = int(round(confidence * 10))
    digits = t("utterance.tenths_digits")
    stake = t("utterance.stake", tenths=digits[10 - tenths] if 1 <= tenths <= 10 else "")
    # Asking "X, is that so?" while staking under half on X says the opposite of what it
    # means. Below even odds the question is put as the doubt it is.
    template = "utterance.ask_low" if tone == "ask" and confidence < 0.5 else f"utterance.{tone}"
    parts.append(t(template, conclusion=conclusion, stake=stake))

    if basis:
        line = t("utterance.basis", basis=basis)
        if fresh(line):
            parts.append(line)
    parts.append(t("utterance.due", date=due_at.strftime(t("utterance.date_format"))))
    # The caveat is honest and it is the same sentence every time; said once it is a disclosure,
    # said on every message it is noise that trains the reader to skip the end of the line.
    if not calibrated:
        caveat = t("utterance.uncalibrated")
        if fresh(caveat):
            parts.append(caveat)
    return "".join(parts)


def horizon(results: dict[str, Any], default_days: int = DEFAULT_HORIZON_DAYS) -> datetime:
    """When this guess comes due, taken from the model's own answer about how long it needs."""
    answer = (results.get("horizon") or {}).get("selected")
    # Positional: the option list and the spans it stands for are the same four, in order, so
    # a translated bundle does not also have to restate the arithmetic.
    spans = dict(zip(t("bank.horizon.options"), (1, 7, 30, 90), strict=True))
    days = spans.get(str(answer), default_days)
    return _now() + timedelta(days=days)


def worth_score(results: dict[str, Any]) -> float:
    """Expected value of interrupting, from the ordered ``worth`` question.

    Read as the mass in the top two levels rather than as an argmax: a judgment split evenly
    between "worth it" and "very much worth it" is worth acting on, and an argmax over four
    levels would call that a tie and pick one of them at random.
    """
    probs = (results.get("worth") or {}).get("probabilities") or {}
    # The top two levels of the ordered scale, taken by position for the same reason.
    top_two = t("bank.worth.levels")[-2:]
    return sum(float(probs.get(level, 0.0)) for level in top_two)
