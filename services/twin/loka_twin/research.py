"""Going off to learn something, the way a colleague reads up on what you are working on.

Three steps, each small enough for a 9B model:

1. **What to learn.** From who they are, what they are on, and what it has learned from them,
   the model names one to three things worth reading up on, each as a search query. Or the
   person names one ("go and look up Pearl's PoUW") and that is the topic.
2. **Read.** Search, then open the results in order until a few pages give real text. A page
   that refuses (a bot wall, a JS-only page) is skipped; its search snippet still counts.
3. **Notes.** One model call over what was read: a short summary, three to five points, and
   why it matters to *this* person. The points become learned lines like anything else it
   learned, each tied to the page it came from, and the notes go on the preview desk with the
   links.

Nothing here talks to the person. What it learned reaches them through the desk, the evening
summary, and -- only if it concluded something worth interrupting for -- the usual pipeline.
"""

from __future__ import annotations

import json
import re
from typing import Any

from . import search
from .text import t

#: Pages actually read per topic. Each is up to ``search.MAX_TEXT`` characters, and the model
#: reads all of them in one call.
PAGES = 3
#: Results tried before giving up on finding readable pages.
TRIES = 6
PAGE_CHARS_FOR_MODEL = 2500
#: Different searches tried for one topic before giving up.
MAX_QUERIES = 3


def topics(backend: Any, *, who: str, recent: str, done: list[str]) -> list[dict[str, str]]:
    """Things worth reading up on for this person, best first. Empty without a model."""
    reply = backend.complete(
        t("prompts.topics.system"),
        t("prompts.topics.user", who=who or t("voice.who_unknown"),
          recent=recent or t("research.nothing_recent"),
          done=t("voice.problem_join").join(done[-10:]) or t("research.none_done")),
    )
    if reply is None:
        return []
    out = []
    for item in _array(reply[0]):
        if not isinstance(item, dict):
            continue
        topic = str(item.get("topic") or "").strip()
        query = str(item.get("query") or topic).strip()
        if topic and query and topic not in done:
            out.append({"topic": topic[:40], "query": query[:80],
                        "why": str(item.get("why") or "")[:80]})
    return out[:3]


def queries(backend: Any, *, who: str, topic: str) -> list[str]:
    """Two or three precise searches for a topic. The topic itself when there is no model."""
    reply = backend.complete(
        t("prompts.queries.system"),
        t("prompts.queries.user", who=who or t("voice.who_unknown"), topic=topic),
    )
    found = [str(q).strip()[:100] for q in (_array(reply[0]) if reply else [])
             if isinstance(q, str) and q.strip()]
    return (found or [topic])[:MAX_QUERIES]


def _pick(backend: Any, topic: str, results: list[dict[str, str]]) -> list[dict[str, str]]:
    """The results that are plausibly about the topic, by the model's reading of title and
    snippet. Opening every result wastes the budget on dictionaries and namesakes."""
    listing = "\n".join(f"{i + 1}. {r['title']} -- {r['snippet'][:120]}"
                         for i, r in enumerate(results))
    reply = backend.complete(t("prompts.pick.system"),
                             t("prompts.pick.user", topic=topic, results=listing))
    if reply is None:
        return results
    picked = [results[i - 1] for i in _array(reply[0])
              if isinstance(i, int) and 1 <= i <= len(results)]
    return picked


def study(backend: Any, *, who: str, name: str | None, topic: str, query: str | None = None
          ) -> dict[str, Any] | None:
    """Search, read and take notes on one topic. None when nothing relevant could be found.

    Tries each planned query in turn and stops at the first whose pages the notes call
    relevant. Notes on pages that turned out to be about something else are not kept: a
    dictionary entry for the word "pearl" is not something it learned about Pearl.
    """
    plan = [query] if query and query != topic else []
    plan += [q for q in queries(backend, who=who, topic=topic) if q not in plan]
    total = 0
    for q in plan[:MAX_QUERIES]:
        results = search.search(q, limit=TRIES)
        total += len(results)
        chosen = _pick(backend, topic, results) if results else []
        if not chosen:
            continue
        notes = _read_and_note(backend, who=who, name=name, topic=topic, results=chosen)
        if notes is not None:
            notes["query"] = q
            notes["features"]["results"] = total
            return notes
    return None


def _read_and_note(backend: Any, *, who: str, name: str | None, topic: str,
                   results: list[dict[str, str]]) -> dict[str, Any] | None:
    pages: list[dict[str, Any]] = []
    for r in results:
        page = search.fetch(r["url"])
        if page:
            pages.append({**page, "title": page["title"] or r["title"]})
        if len(pages) >= PAGES:
            break
    # Whatever could not be opened still has a snippet, and a snippet is better than nothing.
    read = pages or [{"url": r["url"], "title": r["title"], "text": r["snippet"]}
                     for r in results[:PAGES] if r["snippet"]]
    if not read:
        return None

    material = "\n\n".join(
        t("research.page", n=i + 1, title=p["title"], text=p["text"][:PAGE_CHARS_FOR_MODEL])
        for i, p in enumerate(read)
    )
    reply = backend.complete(
        t("prompts.notes.system"),
        t("prompts.notes.user", who=who or t("voice.who_unknown"), name=name or t("voice.you"),
          topic=topic, material=material),
    )
    notes = _object(reply[0]) if reply else {}
    if notes.get("relevant") is False:
        return None
    summary = str(notes.get("summary") or "").strip()
    matters = str(notes.get("matters") or "").strip()
    learned = []
    for point in notes.get("points") or []:
        if not isinstance(point, dict) or not str(point.get("text") or "").strip():
            continue
        idx = point.get("source")
        src = read[idx - 1] if isinstance(idx, int) and 1 <= idx <= len(read) else None
        learned.append({"text": str(point["text"]).strip()[:100], "quote": "",
                        "about": "work", "verdict": None,
                        "source_url": src["url"] if src else None})
    if not learned and not summary:
        return None
    sources = search.as_sources(read)
    excerpt = "\n\n".join(part for part in [
        summary,
        "\n".join(t("material.learned_line", text=x["text"]) for x in learned),
        t("research.matters", text=matters) if matters else "",
    ] if part)
    return {
        "title": topic,
        "summary": summary,
        "matters": matters,
        "meta": t("research.meta", pages=len(pages), results=len(results)),
        "excerpt": excerpt,
        "sources": sources,
        "learned": learned[:5],
        "state_text": t("research.state", topic=topic, summary=summary or excerpt[:600],
                        matters=matters),
        "features": {"pages": len(pages), "results": len(results)},
    }


def _array(text: str) -> list[Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    match = re.search(r"\[.*\]", text, re.S)
    try:
        value = json.loads(match.group(0)) if match else []
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def _object(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        value = json.loads(match.group(0)) if match else {}
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
