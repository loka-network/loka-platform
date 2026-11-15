"""Things a person hands their twin to read, other than a repository.

Exported files, not live accounts: an ``.eml`` or ``.mbox`` saved out of a mail client, a
Telegram ``result.json`` or a WeChat text export, a Markdown or text note. Each is read on this
machine and turned into the same three things the git observer produces:

    excerpt      what the preview desk shows -- the words themselves, capped
    state_text   what the judge and the voice are told about it
    features     counts, for the record

Why files first. Connecting a live mailbox means OAuth, token storage and a sync loop, and a
mistake there reads someone's whole inbox; an exported file is exactly what they chose to hand
over, nothing more, and that matches what the grants screen promises. A live connector can
produce the same shape later without anything downstream changing.

What is skipped is skipped here, before anything is stored: one-time codes, bank and billing
mail (by sender and subject markers kept in the locale), attachments, images.
"""

from __future__ import annotations

import email
import json
import mailbox
import os
import re
from email import policy
from html import unescape
from typing import Any

from .text import t

#: What the preview desk keeps of a file. Enough to read and quote from, small enough that a
#: 9B model can take all of it when it learns from it.
EXCERPT_CHARS = 6000

#: The most recent messages read from a mailbox or chat export.
RECENT_ITEMS = 40

FILE_KINDS = (".eml", ".mbox", ".json", ".txt", ".md", ".markdown")


class NotReadable(RuntimeError):
    """A file this reader does not know how to read; the message is said to the person."""


def can_read(path: str) -> bool:
    return os.path.isfile(path) and path.lower().endswith(FILE_KINDS)


def read(path: str) -> dict[str, Any]:
    """``{scope, kind, title, meta, excerpt, state_text, features}`` for one exported file."""
    lower = path.lower()
    try:
        if lower.endswith(".eml"):
            return _mail([_parse_eml(path)], os.path.basename(path))
        if lower.endswith(".mbox"):
            box = mailbox.mbox(path, factory=lambda f: email.message_from_binary_file(
                f, policy=policy.default))
            messages = list(box)[-RECENT_ITEMS:]
            return _mail(messages, os.path.basename(path))
        if lower.endswith(".json"):
            return _telegram(path)
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if lower.endswith(".txt") and _looks_like_chat(text):
            return _chat_text(text, os.path.basename(path))
        return _doc(text, os.path.basename(path))
    except NotReadable:
        raise
    except Exception as exc:          # a corrupt export is a reply, not a 500
        raise NotReadable(t("readers.broken", name=os.path.basename(path))) from exc


# ═══════════════════════════════════════ mail ════════════════════════════════════════════


def _parse_eml(path: str) -> email.message.EmailMessage:
    with open(path, "rb") as fh:
        return email.message_from_binary_file(fh, policy=policy.default)


def _body(msg: Any) -> str:
    part = msg.get_body(preferencelist=("plain", "html")) if hasattr(msg, "get_body") else None
    if part is None:
        return ""
    text = part.get_content()
    if part.get_content_type() == "text/html":
        text = unescape(re.sub(r"<[^>]+>", " ", text))
    # Quoted history is the previous message again; keep only what this one says.
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith(">") or re.match(t("readers.mail.quote_header"), line):
            break
        lines.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _skipped(msg: Any) -> bool:
    head = f"{msg.get('from', '')} {msg.get('subject', '')}".lower()
    return any(marker in head for marker in t("readers.mail.skip_markers"))


def _mail(messages: list[Any], name: str) -> dict[str, Any]:
    kept = [m for m in messages if not _skipped(m)]
    skipped = len(messages) - len(kept)
    if not kept:
        raise NotReadable(t("readers.mail.nothing_left", skipped=skipped))
    blocks = []
    for msg in kept:
        blocks.append(t(
            "readers.mail.block",
            sender=_name_only(str(msg.get("from", ""))), subject=str(msg.get("subject", "")),
            date=str(msg.get("date", ""))[:25], body=_body(msg)[:1200],
        ))
    excerpt = "\n\n".join(blocks)[:EXCERPT_CHARS]
    if len(kept) == 1:
        title = str(kept[0].get("subject", "")) or name
        meta = t("readers.mail.meta_one", sender=_name_only(str(kept[0].get("from", ""))),
                 date=str(kept[0].get("date", ""))[:25])
    else:
        title = t("readers.mail.title_many", count=len(kept), name=name)
        meta = t("readers.mail.meta_many", count=len(kept), skipped=skipped)
    return {
        "scope": "mail", "kind": "mail", "title": title, "meta": meta, "excerpt": excerpt,
        "state_text": t("readers.mail.state", count=len(kept), excerpt=excerpt[:1500]),
        "features": {"messages": len(kept), "skipped": skipped},
    }


def _name_only(sender: str) -> str:
    """The display name, not the address: the address adds nothing a twin needs."""
    name = re.sub(r"<[^>]*>", "", sender).strip().strip('"')
    return name or sender.split("@")[0]


# ═══════════════════════════════════════ chat ════════════════════════════════════════════


_CHAT_LINE = re.compile(r"^\s*(\[?[\d\-/: ]{8,}\]?\s*)?[^\s:：]{1,24}\s*[:：]\s*\S")


def _looks_like_chat(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()][:80]
    return bool(lines) and sum(bool(_CHAT_LINE.match(line)) for line in lines) / len(lines) > 0.5


def _telegram(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        raise NotReadable(t("readers.unknown_json", name=os.path.basename(path)))
    lines = []
    for msg in data["messages"][-RECENT_ITEMS * 5:]:
        text = msg.get("text")
        if isinstance(text, list):
            text = "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in text)
        if msg.get("type") != "message" or not text:
            continue
        lines.append(f"{msg.get('from') or '?'}: {str(text).strip()}")
    return _chat_lines(lines, str(data.get("name") or os.path.basename(path)))


def _chat_text(text: str, name: str) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return _chat_lines(lines[-RECENT_ITEMS * 5:], name)


def _chat_lines(lines: list[str], name: str) -> dict[str, Any]:
    if not lines:
        raise NotReadable(t("readers.chat.empty", name=name))
    excerpt = "\n".join(lines)[-EXCERPT_CHARS:]
    return {
        "scope": "chat", "kind": "chat", "title": name,
        "meta": t("readers.chat.meta", count=len(lines)),
        "excerpt": excerpt,
        "state_text": t("readers.chat.state", name=name, count=len(lines),
                        excerpt=excerpt[-1500:]),
        "features": {"lines": len(lines)},
    }


# ═══════════════════════════════════════ documents ═══════════════════════════════════════


def _doc(text: str, name: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        raise NotReadable(t("readers.doc.empty", name=name))
    first = next((line.strip("# ").strip() for line in text.splitlines() if line.strip()), name)
    excerpt = text[:EXCERPT_CHARS]
    return {
        "scope": "docs", "kind": "docs", "title": first[:60] or name,
        "meta": t("readers.doc.meta", name=name, chars=len(text)),
        "excerpt": excerpt,
        "state_text": t("readers.doc.state", title=first[:60], excerpt=excerpt[:1500]),
        "features": {"chars": len(text)},
    }
