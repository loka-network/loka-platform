"""How long uploaded material is kept, in full.

Kept, by default. The extractor is a 9B model whose prompt and ontology will change many times
in the first months, and every kept record can be learned again (``relearn``) each time it
does; a cleared one cannot. Text is small -- a year of someone's chat export is megabytes --
so the cost of keeping it is not space. It is privacy: an upload is full of other people's
words. So the window is a setting, not a constant: unset while the product is being built,
and set (``LOKA_MEMORY_KEEP_RAW_HOURS``, e.g. 720 for thirty days) once real people use it.

Clearing takes only the text. The record row stays -- what was read, when, how long it was,
that it was cleared -- and every quote that serves as evidence lives in the evidence table, so
what was learned and where it came from both survive.

Only uploads: what the owner said in chat is the memory itself, and a page it read on the web
was never stored in full to begin with (only its URL and the notes).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Any

RAW_CHANNELS = ("material",)
CLEARED = "[原文已按保留期限清除，只保留证据里的引文]"


def keep_raw_from_env() -> float | None:
    """Hours to keep uploaded text, or None to keep it."""
    raw = os.getenv("LOKA_MEMORY_KEEP_RAW_HOURS", "").strip()
    try:
        hours = float(raw)
    except ValueError:
        return None
    return hours if hours > 0 else None


def due_for_purge(mem: Any, twin_id: str, at: datetime) -> list[dict[str, Any]]:
    hours = getattr(mem, "keep_raw_hours", None)
    if not hours:
        return []
    cutoff = at - timedelta(hours=hours)
    return [r for r in mem.store.list_records(twin_id, limit=5000)
            if r["channel"] in RAW_CHANNELS and not (r.get("meta") or {}).get("purged_at")
            and _aware(r["said_at"], at) <= cutoff]


def purge(mem: Any, twin_id: str, at: datetime | None = None) -> dict[str, Any]:
    at = at or mem.now()
    records = due_for_purge(mem, twin_id, at)
    for r in records:
        meta = dict(r.get("meta") or {})
        meta["purged_at"] = at.isoformat()
        meta["chars"] = len(r.get("text") or "")
        mem.store.update_record(r["record_id"], text=CLEARED, meta=meta)
    return {"purged": len(records)}


def _aware(moment: datetime, ref: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=ref.tzinfo)
