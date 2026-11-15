"""What the person just typed, before anything is judged about it.

A twin that seals a guess about a two-word acknowledgement has put a row in its ledger that can
never be settled: there is no claim in "ok, go ahead", so there is nothing a date six weeks out
could confirm or refute. Worse, it reads as not listening — the reply is a full judgment, stake
and deadline and all, about nothing that was said.

The other case this catches is a path or a link. Handed one, the twin used to judge the string
as if it were a sentence, which is the one failure mode worth more than all the others put
together: it implied it had looked. It has no observer and cannot open anything, and saying so
is both true and the only move that gets the conversation anywhere.

Deliberately rule-based rather than a model call. Both questions are about the shape of the
text and not its meaning, a model would add a round trip to every message typed, and a model
that got this wrong would reintroduce exactly the failure it was brought in to prevent.
"""

from __future__ import annotations

import re
from typing import Literal

from .text import t

Kind = Literal["judgeable", "acknowledgement", "path", "link"]

#: Everything that is punctuation or space in either language, for length that means content.
_NOISE = re.compile(r"[\s。．.,，、;；:：!！?？~…\-—_\"'“”‘’()（）\[\]【】]+")

_LINK = re.compile(r"^(https?|ftp|ssh|git)://|^www\.", re.I)
#: A posix path, a home-relative one, or a Windows drive. Requires a separator so that an
#: ordinary sentence containing a slash is not mistaken for one.
_PATH = re.compile(r"^(~?/|\./|\.\./|[A-Za-z]:[\\/])\S*[\\/]\S*$|^/\S+$")


def classify(text: str) -> Kind:
    """What kind of thing this is, as far as the shape of it can tell.

    Only the whole message counts. Someone who writes a paragraph and happens to mention a path
    in it has said something, and the path is a detail of it rather than the message.
    """
    stripped = text.strip()
    if not stripped:
        return "acknowledgement"
    if _LINK.match(stripped) and " " not in stripped:
        return "link"
    if _PATH.match(stripped) and " " not in stripped:
        return "path"

    bare = _NOISE.sub("", stripped)
    if bare.lower() in {a.lower() for a in t("nothing_to_judge.acknowledgements")}:
        return "acknowledgement"
    if len(bare) < int(t("nothing_to_judge.min_chars")):
        return "acknowledgement"
    return "judgeable"


def reply_for(kind: Kind) -> str | None:
    """What to say instead of a judgment, or None when there is a judgment to make.

    Each of these is an answer, not a refusal: being spoken to always gets a response, and the
    response says what it would need in order to have something to say.
    """
    if kind == "judgeable":
        return None
    if kind == "path":
        return t("cannot_read.path")
    if kind == "link":
        return t("cannot_read.link")
    return t("nothing_to_judge.reply")
