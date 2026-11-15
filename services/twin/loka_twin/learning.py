"""What the twin learned from what it was shown, and the day's summary of it.

Two jobs, both small on purpose:

**Learning from one thing.** After it reads an email, a chat export, a note or a repository,
the model is asked what this says about the person -- their work, the people around them, how
they do things -- as two to four short lines, each with the exact words in the material that
support it. The quote is checked against the material: a line whose quote is not in there is
kept without one, so the preview desk only ever highlights words that are actually on the
page. The person can mark each line right or wrong; wrong ones are never used again.

**The day's summary.** Everything it learned today that was not marked wrong, grouped the way
the person reads about themselves, plus what it took from today's conversation, plus one line
it is unsure about for them to settle. Built from rows, not written fresh by a model, so the
summary never says it learned something there is no row for.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from .text import t

ABOUT = ("work", "people", "style")
MAX_ITEMS = 4


def learn(
    backend: Any, *, who: str, kind: str, excerpt: str, name: str | None = None
) -> list[dict[str, Any]]:
    """Two to four things this material says about them. Empty when the model cannot answer."""
    if not excerpt.strip():
        return []
    reply = backend.complete(
        t("prompts.learn.system"),
        t("prompts.learn.user", who=who or t("voice.who_unknown"), name=name or t("voice.you"),
          kind=t(f"readers.kind.{kind}"), excerpt=excerpt[:4000]),
    )
    if reply is None:
        return []
    return _validated(_parse_array(reply[0]), excerpt, who=who)


def _parse_array(text: str) -> list[Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"\[.*\]", text, re.S)
    if not match:
        return []
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return []
    return value if isinstance(value, list) else []


#: A quote shorter than this proves nothing: two or three characters are on almost any page.
MIN_QUOTE = 6


def _validated(items: list[Any], excerpt: str, who: str = "") -> list[dict[str, Any]]:
    """Keep only lines the material itself supports, by a quote that is really in it.

    The model is told who the person is so it knows whom it is reading for, and a 9B model
    then hands parts of that profile back as things it "learned" from the material -- "you
    ship at 70 points", which they ticked at registration, filed under their repository. On
    a screen whose whole claim is that every line has a source, that is the one failure that
    cannot be allowed. The quote is the proof: a line without words on the page behind it is
    dropped, not kept without a source.

    A quote alone is not enough either: the model learned to attach a real quote to a line
    whose substance is the profile ("you ship first and polish later" -- their own answer --
    hung on a sentence about abandoned branches). So a line is also dropped when it uses
    wording that is in the profile and nowhere in the material.
    """
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text or any(text == o["text"] for o in out):
            continue
        quote = _locate(str(item.get("quote") or "").strip(), excerpt)
        if quote is None or _borrowed(text, who, excerpt):
            continue
        about = item.get("about") if item.get("about") in ABOUT else "work"
        out.append({"text": text[:80], "quote": quote, "about": about, "verdict": None})
        if len(out) >= MAX_ITEMS:
            break
    return out


_HAN_RUN = re.compile(r"[\u4e00-\u9fff]{3,}")
#: Names and technologies as they are written in a profile: "Web3", "Loka", "Kubernetes".
#: Three characters, because two-letter words ("AI", "ML", "Go") are in half the sentences
#: anyone writes and would drop lines that are genuinely about the material.
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z0-9.+#_-]{2,}")


def _borrowed(text: str, who: str, excerpt: str) -> bool:
    """Whether the line says something in the profile's words that the material never says.

    Three-character runs of Chinese: short enough to catch a phrase lifted from the profile
    (three characters of "ships first"), long enough that ordinary words do not trip it. The profile talks
    about them in the third person and the lines address them as "you", so the shared
    pronoun scaffolding does not match.

    The same test for Latin words, which the Chinese run cannot see at all: a profile says
    "founder of Loka Labs, builds Web3 infrastructure", and a line hanging "your changes at
    Loka Labs" on a real quote about directories is the profile again, wearing the
    material's source. Matched without case, since a model recasing a name has still taken
    it from the profile.
    """
    if not who:
        return False
    for run in _HAN_RUN.findall(text):
        for i in range(len(run) - 2):
            gram = run[i:i + 3]
            if gram in who and gram not in excerpt:
                return True
    who_lower, excerpt_lower = who.lower(), excerpt.lower()
    for word in _LATIN_WORD.findall(text):
        word = word.lower()
        if word in who_lower and word not in excerpt_lower:
            return True
    return False


def _locate(quote: str, excerpt: str) -> str | None:
    """The words as they actually appear in the material, or None if they do not.

    Exact first. Then ignoring whitespace, which the model adds and drops freely ("x/80%" for
    "x/ 80%"), returning the span from the material so the desk can highlight it.
    """
    if len(re.sub(r"\s", "", quote)) < MIN_QUOTE:
        return None
    if quote in excerpt:
        return quote[:60]
    chars = [re.escape(c) for c in quote if not c.isspace()]
    match = re.search(r"\s*".join(chars), excerpt)
    return match.group(0)[:60] if match else None


# ═══════════════════════════════════════ the day ═════════════════════════════════════════


def local_day(zone: str | None, now: datetime) -> tuple[str, datetime, datetime]:
    """Today in their clock: ``(YYYY-MM-DD, start, end)`` as UTC instants."""
    try:
        tz = ZoneInfo(zone or "UTC")
    except Exception:
        tz = timezone.utc
    local = now.astimezone(tz)
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return (start.strftime("%Y-%m-%d"), start.astimezone(timezone.utc),
            (start + timedelta(days=1)).astimezone(timezone.utc))


def digest(
    *,
    day: str,
    materials: list[dict[str, Any]],
    from_chat: list[dict[str, Any]],
    skipped: int,
    chat_context_id: str | None = None,
) -> dict[str, Any]:
    """The summary for one day, from what is on record for it.

    ``materials`` are the contexts it read today (each with ``learned``), ``from_chat`` what
    it took from today's conversation. Lines marked wrong are left out; the first line nobody
    has confirmed yet is offered back as the one it is unsure about.
    """
    groups: dict[str, list[dict[str, Any]]] = {a: [] for a in ABOUT}
    counts: dict[str, int] = {}
    unsure: dict[str, Any] | None = None

    def take(item: dict[str, Any], source: dict[str, Any], index: int) -> None:
        nonlocal unsure
        if item.get("verdict") == "wrong":
            return
        entry = {"text": item["text"], "source": source, "index": index,
                 "confirmed": item.get("verdict") == "right"}
        groups[item.get("about") if item.get("about") in ABOUT else "work"].append(entry)
        if unsure is None and not entry["confirmed"]:
            unsure = entry

    for m in materials:
        counts[m["kind"]] = counts.get(m["kind"], 0) + 1
        source = {"context_id": m["context_id"], "kind": m["kind"], "title": m["title"]}
        for i, item in enumerate(m.get("learned") or []):
            take(item, source, i)
    for i, item in enumerate(from_chat):
        take(item, {"context_id": chat_context_id, "kind": "conversation",
                    "title": t("readers.kind.conversation")}, i)

    total = sum(len(v) for v in groups.values())
    seen = t("digest.join").join(
        t("digest.seen_item", count=n, kind=t(f"readers.kind.{k}")) for k, n in counts.items()
    )
    return {
        "day": day,
        "headline": t("digest.headline", count=total) if total else t("digest.nothing"),
        "seen": seen or t("digest.seen_none"),
        "skipped": t("digest.skipped", count=skipped) if skipped else "",
        "groups": [
            {"about": a, "head": t(f"digest.about.{a}"), "items": groups[a]}
            for a in ABOUT if groups[a]
        ],
        "unsure": unsure,
        "total": total,
    }
