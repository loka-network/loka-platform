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
    return _validated(_parse_array(reply[0]), excerpt)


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


def _validated(items: list[Any], excerpt: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text or any(text == o["text"] for o in out):
            continue
        quote = str(item.get("quote") or "").strip()
        # Only words that are on the page get highlighted on the page.
        if quote and quote not in excerpt:
            quote = ""
        about = item.get("about") if item.get("about") in ABOUT else "work"
        out.append({"text": text[:80], "quote": quote[:60], "about": about, "verdict": None})
        if len(out) >= MAX_ITEMS:
            break
    return out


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
