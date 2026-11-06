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


def decide_tone(
    confidence: float,
    *,
    can_assert: bool,
    spoken_today: int,
    daily_cap: int,
    calibrated: bool,
    worth_speaking: float,
) -> tuple[Tone, str]:
    """The tone, and the reason — which is shown to the user, not only logged.

    The reason is part of the contract. "I held this back because I had already interrupted you
    three times" is a sentence that makes the silence legible; a twin that simply goes quiet is
    indistinguishable from one that has crashed.

    ``can_assert`` is false for a twin too new to have been right or wrong often enough for a
    claim to mean anything. It caps the tone at a question rather than silencing it: the old
    design held a new twin quiet for a fortnight, which left the user with an empty screen and
    threw away the period when asking teaches it the most.
    """
    if spoken_today >= daily_cap:
        # A cap of zero is a setting, not an edge case: "record everything, say nothing" is a
        # thing people ask for, and it should read back as their own choice rather than as the
        # twin having run out of turns.
        if daily_cap <= 0:
            return "silent", "你把它设成了只记录、不出声"
        return "silent", f"今天已经打扰你 {spoken_today} 次了，这条留着"
    if worth_speaking < 0.5:
        return "silent", "就算说对了，也不值得打断你"

    margin = 0.0 if calibrated else LOCALE_MARGIN
    if confidence >= SPEAK_DIRECT + margin:
        return ("assert", "有把握") if can_assert else ("ask", "还太新，再有把握也先问着")
    if confidence >= SPEAK_AS_QUESTION + margin:
        return "ask", "有点把握，但不够直接说"
    return "silent", "把握不够"


def utterance(
    *,
    tone: Tone,
    conclusion: str,
    confidence: float,
    rule_text: str | None,
    basis: str | None,
    due_at: datetime,
    calibrated: bool,
) -> str:
    """The sentence itself.

    Three things are always in it when they exist, because each one is doing a job:
    the rule, so the user hears their own words and not the system's; the basis, so the claim
    is checkable rather than asserted; and the date, because a guess with a settlement day on it
    is the only kind that can ever be wrong out loud.
    """
    parts: list[str] = []
    if rule_text:
        parts.append(f"按你自己定的规矩——{rule_text}。")

    tenths = int(round(confidence * 10))
    stake = f"我押{'十九八七六五四三二一'[10 - tenths] if 1 <= tenths <= 10 else ''}成"
    if tone == "assert":
        parts.append(f"{conclusion}。{stake}。")
    else:
        parts.append(f"{conclusion}，是吗？{stake}。")

    if basis:
        parts.append(f"依据是{basis}。")
    parts.append(f"{due_at.strftime('%m 月 %d 日')}到期，到时候你打我脸。")
    if not calibrated:
        parts.append("（我还在学怎么估自己的把握，这个数先别太当真。）")
    return "".join(parts)


def horizon(results: dict[str, Any], default_days: int = DEFAULT_HORIZON_DAYS) -> datetime:
    """When this guess comes due, taken from the model's own answer about how long it needs."""
    answer = (results.get("horizon") or {}).get("selected")
    days = {"今天": 1, "本周": 7, "这个月": 30, "更久": 90}.get(str(answer), default_days)
    return _now() + timedelta(days=days)


def worth_score(results: dict[str, Any]) -> float:
    """Expected value of interrupting, from the ordered ``worth`` question.

    Read as the mass above "一般" rather than as an argmax: a judgment split evenly between
    "值" and "非常值" is worth acting on, and an argmax over four levels would call it a tie.
    """
    probs = (results.get("worth") or {}).get("probabilities") or {}
    return float(probs.get("值", 0.0)) + float(probs.get("非常值", 0.0))
