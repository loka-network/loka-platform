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

Kind = Literal[
    "judgeable", "acknowledgement", "path", "link", "asked_us", "about_the_chat",
    "who_are_you", "small_talk",
]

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
    if _asks_the_twin(stripped):
        return "asked_us"
    if _about_the_chat(stripped):
        return "about_the_chat"
    if any(mark in stripped.lower() for mark in t("who_are_you.marks")):
        return "who_are_you"
    if any(mark in stripped for mark in t("small_talk.marks")):
        # Goodnights, see-you-laters. Judging "I'm off to bed" sealed a claim about their
        # decisions coming due next week; there is nothing in a goodbye to be held to.
        return "small_talk"
    return "judgeable"


def _about_the_chat(text: str) -> bool:
    """A line about the conversation itself: "what did you mean", "say that again".

    These were judged like anything else, so "what did you mean? I didn't get it" was sealed as a
    claim about their work and then held back for having nothing settleable in it -- the
    person asked a question and got silence. There is nothing here to take a side on; there is
    a previous line to explain, and only the voice, which reads the thread, can do that.
    """
    return any(mark in text for mark in t("about_the_chat.marks"))


def _asks_the_twin(text: str) -> bool:
    """A question put to the twin, rather than a situation that happens to be phrased as one.

    The distinction is the whole of it. "Should I rewrite this layer" is a question about
    their work and the twin is supposed to take a side on it. "Do I need to give you some
    material?" is a question about the twin, and staking seven tenths on an answer to it is
    the single worst thing this service did: it read as not having understood the sentence at
    all, because it had not.

    Told apart by who the question is about, not by the question mark: a request addressed to
    the twin names it. Both markers must be present, so a situation that merely mentions the
    twin in passing is still judged.
    """
    if not any(mark in text for mark in t("asked_us.marks")):
        return False
    return any(word in text for word in t("asked_us.about_the_twin"))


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
    if kind == "asked_us":
        # Answered with what it wants, not with a yes: the question is nearly always some
        # form of "what do you need from me", and naming the thing is the only answer that
        # moves the conversation.
        return t("asked_us.reply")
    if kind == "about_the_chat":
        return t("about_the_chat.reply")
    if kind == "who_are_you":
        return t("who_are_you.reply")
    if kind == "small_talk":
        return t("small_talk.reply")
    return t("nothing_to_judge.reply")


def research_topic(text: str) -> str | None:
    """What they asked it to go and read up on ("go and look up Pearl's PoUW"), or None.

    Only when the message is the request: the marker has to be there and something has to be
    left once it is taken out. "I looked through the logs yesterday" mentions searching; it is
    not a request, and the marker list is written as imperatives for that reason.
    """
    stripped = text.strip()
    if _asks_whether(stripped):
        return None
    english = re.match(r"^(?:please\s+)?(?:look up|research|search for|find out about)\s+(.+)$",
                       stripped, re.I)
    if english:
        return english.group(1).strip().rstrip("?!.").strip() or None
    for mark in sorted(t("research.marks"), key=len, reverse=True):
        at = stripped.find(mark)
        if at == -1 or at > 6:
            continue
        topic = (stripped[at + len(mark):] or stripped[:at]).strip()
        topic = _NOISE.sub(" ", topic).strip()
        topic = _TAIL.sub("", topic).strip()
        if len(topic) < 2 or topic in t("research.too_vague"):
            return None
        return topic
    return None


#: A yes-or-no ending, with any trailing punctuation already removed by the caller.
_TAIL = re.compile("[" + "".join(t("research.question_tails")) + "]+$")


def _asks_whether(text: str) -> bool:
    """Whether this asks if it *can*, rather than telling it to.

    "Can you look things up online for me?" carries the same marker as "look up X for me",
    and was answered by going to search for "things online" -- a question about what it is
    became a nonsense errand, which is the same failure as staking a guess on a greeting.
    A yes-or-no ending is what separates them: nobody phrases an errand as "look up X, yes?".
    """
    without_punctuation = _NOISE.sub("", text)
    return bool(_TAIL.search(without_punctuation))
