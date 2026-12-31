"""Work that goes on after the page that asked for it is closed.

Each message runs on its own thread and keeps the events it produced. A page watches a run: it
gets everything so far, then the rest as it happens, and it can leave without ending anything.
Kept in this process, like the jobs that read things. A restart ends what was running, and the
conversation says so because the message was stored before the work began.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

#: A silent connection is dropped by proxies, and a closed page is only noticed on a write.
PING_SECONDS = 5.0
#: Finished runs kept per twin, for a page that asks a moment too late.
KEEP_FINISHED = 3
#: How long a page gets to pick up the end before the run counts as unseen.
SEEN_GRACE_SECONDS = 2.0


class Busy(Exception):
    """That conversation is still working on the last message."""


class Run:
    def __init__(self, twin_id: str, session_id: str, prompt: str) -> None:
        self.id = f"run_{uuid.uuid4().hex[:12]}"
        self.twin_id = twin_id
        self.session_id = session_id
        self.prompt = prompt
        self.started_at = datetime.now(UTC)
        self.finished = False
        self.stopping = False
        self._chunks: list[str] = []
        self._changed = threading.Condition()
        self._seen = threading.Event()

    def add(self, chunk: str) -> None:
        with self._changed:
            self._chunks.append(chunk)
            self._changed.notify_all()

    def finish(self) -> None:
        with self._changed:
            self.finished = True
            self._changed.notify_all()

    def was_seen(self) -> bool:
        """Whether a page got the answer, or was there when it ended without one."""
        return self._seen.wait(SEEN_GRACE_SECONDS)

    def watch(self) -> Iterator[str]:
        sent = 0
        while True:
            with self._changed:
                if sent == len(self._chunks) and not self.finished:
                    self._changed.wait(PING_SECONDS)
                new, finished = self._chunks[sent:], self.finished
            for chunk in new:
                if chunk.startswith("event: answer\n"):
                    self._seen.set()
                yield chunk
            sent += len(new)
            if finished:
                self._seen.set()
                return
            if not new:
                yield ": still working\n\n"

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "session_id": self.session_id, "prompt": self.prompt,
                "at": self.started_at.isoformat(), "stopping": self.stopping}


_lock = threading.Lock()
_runs: dict[str, list[Run]] = {}


def start(twin_id: str, session_id: str, prompt: str) -> Run:
    with _lock:
        kept = _runs.setdefault(twin_id, [])
        if any(not r.finished and r.session_id == session_id for r in kept):
            raise Busy
        finished = [r for r in kept if r.finished][-KEEP_FINISHED:]
        run = Run(twin_id, session_id, prompt)
        _runs[twin_id] = [r for r in kept if not r.finished or r in finished] + [run]
        return run


def find(twin_id: str, run_id: str) -> Run | None:
    with _lock:
        return next((r for r in _runs.get(twin_id, []) if r.id == run_id), None)


def live(twin_id: str) -> list[Run]:
    with _lock:
        return [r for r in _runs.get(twin_id, []) if not r.finished]
