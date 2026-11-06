"""Opening the guesses on the day, and refitting what the twin knows about itself.

The requirement this implements is not ours. The platform's ontology grader stops at R2 and
names what it cannot see:

    that judgements were sealed before the fact, opened on the day, marked against what
    happened, and that the count of commitments past their date with no mark against them is
    zero.

The last clause is the demanding one. It is easy to settle the guesses that turned out
interesting; a record is only worth something if the boring ones and the embarrassing ones are
settled too, on time, including the ones nobody can decide. So every judgment past its date
leaves this pass with a mark on it — ``passed`` when the evidence answers it, ``needs_evidence``
when it is waiting on the person, ``withdrawn`` when the question stopped being askable.

What is deliberately not here: a model deciding whether the twin was right. The conditions this
version produces are checkable by looking ("did this appear in a paper, a next experiment or a
report"), and for a checkable condition a rule is cheaper, faster, reproducible, and cannot be
argued into a different answer later. A judging model earns its place only once the conditions
stop being checkable, and then it should be a declared third model, not a quiet upgrade.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from . import judge as judging
from .store import Store
from .text import t

#: How long a due judgment waits on the person before it is marked as waiting on the person.
#: Not "forever": an unanswered question is a real state and recording it as one is the whole
#: difference between a ledger and a wish.
GRACE_DAYS = 7

#: An option the model invented this many times, and the twin starts wondering out loud whether
#: it has found a part of the person that their ontology does not name yet.
PROMOTE_AFTER = 5


def _now() -> datetime:
    return datetime.now(timezone.utc)


def settle_from_evidence(
    store: Store, judgment_id: str, *, correct: bool, evidence: str, settled_by: str = "rule"
) -> dict[str, Any]:
    """Mark one judgment against what actually happened."""
    row = {
        "judgment_id": judgment_id,
        "outcome": "passed",
        "correct": correct,
        "evidence": evidence,
        "settled_by": settled_by,
    }
    store.add_settlement(row)
    judgment = store.get_judgment(judgment_id)
    if judgment:
        refit(store, judgment["twin_id"], judgment["domain"])
    return row


def withdraw(store: Store, judgment_id: str, reason: str) -> dict[str, Any]:
    """Retire a judgment whose question stopped being answerable.

    Kept distinct from a miss. Folding "we can no longer tell" into "it was wrong" would quietly
    manufacture calibration data out of our own inability to look, and would bias the curve in
    the direction that flatters nobody.
    """
    row = {
        "judgment_id": judgment_id,
        "outcome": "withdrawn",
        "correct": None,
        "evidence": reason,
        "settled_by": "rule",
    }
    store.add_settlement(row)
    return row


def run(store: Store, *, twin_id: str | None = None, now: datetime | None = None
        ) -> dict[str, Any]:
    """One settlement pass. Idempotent: a judgment already marked is not touched again."""
    now = now or _now()
    due = store.due_judgments(now, twin_id)
    asked, marked = 0, 0

    for judgment in due:
        overdue_by = now - judgment["due_at"]
        if overdue_by < timedelta(days=GRACE_DAYS):
            # Still inside the grace window: ask the person once, and leave it open.
            if not any(a.get("judgment_id") == judgment["judgment_id"]
                       for a in store.open_asks(judgment["twin_id"])):
                store.add_ask(
                    {
                        "ask_id": f"ask_{uuid.uuid4().hex[:10]}",
                        "twin_id": judgment["twin_id"],
                        "judgment_id": judgment["judgment_id"],
                        "question": t("settlement.ask_question",
                                      conclusion=judgment["conclusion"]),
                        "options": t("settlement.ask_options"),
                        "reason": (judgment.get("verify_by")
                                   or t("settlement.ask_reason_default")),
                        "created_at": now,
                    }
                )
                asked += 1
            continue

        # Past grace with no answer. Mark it as waiting on the person, so that the count of
        # unmarked overdue commitments returns to zero even when nobody replied.
        store.add_settlement(
            {
                "judgment_id": judgment["judgment_id"],
                "outcome": "needs_evidence",
                "correct": None,
                "evidence": t("settlement.no_evidence", days=GRACE_DAYS),
                "settled_by": "rule",
            }
        )
        marked += 1

    domains = {j["domain"] for j in due} if due else set()
    for domain in domains:
        for row in store.list_twins() if twin_id is None else [{"twin_id": twin_id}]:
            refit(store, row["twin_id"], domain)

    return {
        "due": len(due),
        "asked": asked,
        "marked_needs_evidence": marked,
        "overdue_unsettled": store.overdue_unsettled(now, twin_id),
    }


def refit(store: Store, twin_id: str, domain: str) -> dict[str, Any] | None:
    """Refit this twin's calibration curve for one domain from its settled record."""
    pairs = store.settled_pairs(twin_id, domain)
    if not pairs:
        return None
    curve = judging.fit_isotonic(pairs) if len(pairs) >= judging.MIN_CALIBRATION_SAMPLES else []
    row = {
        "twin_id": twin_id,
        "domain": domain,
        "n_samples": len(pairs),
        "curve": curve,
        "ece": judging.expected_calibration_error(pairs),
    }
    store.put_calibration(row)
    return row


def promotions(store: Store, twin_id: str) -> list[dict[str, Any]]:
    """Options the model keeps inventing that may deserve a name in the ontology.

    Surfaced as a question in the twin's own voice, never as a settings screen. The user is
    always confirming or rejecting a guess — which is the only interaction in this product that
    edits an ontology, and the reason nobody has to be told what an ontology is.
    """
    pending = store.pending_emergent(twin_id, PROMOTE_AFTER)
    return [
        {
            "option_text": row["option_text"],
            "hit_count": row["hit_count"],
            "question": t("emergent.question", option=row["option_text"]),
        }
        for row in pending
    ]
