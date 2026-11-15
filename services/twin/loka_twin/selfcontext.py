"""What the twin notices about itself, when nobody has told it anything.

A twin has two sources of situations and only one of them is a device. The other is its own
record, and almost everything worth saying on a given day is in there: a guess coming due, a
claim it made that nothing has moved on since, a fortnight with no contact at all. None of
that needs to see anyone's files.

The hard case, and the reason this module exists, is the first day. A twin registered an hour
ago has an empty record: no judgments, no settlements, nothing due. If "what it can say" came
only from the ledger it would have nothing, and the product would open on a blank screen —
the exact failure the growth stages were built to remove.

But registration is not nothing. It leaves four things, and one of them is the seed of the
first conversation:

    about / years / background   who this is
    the dilemmas                 which way they lean
    the core question            what this twin is *for*, in their words
    current_thing                the thing hanging over them right now

``current_thing`` plus the core question is already a situation: "he told me a position is
40% down and he cannot decide; that was two days ago and he has not mentioned it since." That
is a sentence a judgment can be made about, and it is available from the minute they sign up.

When they skipped ``current_thing`` the first ask is the one that obtains it, because a twin
that knows a person's trade but not what they are stuck on has nothing specific to be useful
about yet, and asking is how it finds out.

Nothing here invents events. Every line is something the twin can point at in its own record
or in what it was told — which is what keeps the first week from being small talk.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .text import t

#: Below this, a twin that has just spoken has nothing new to add and should stay quiet rather
#: than find something. The scheduler calls often; this is what stops that becoming chatter.
MIN_GAP_HOURS = 4

#: A claim with a date on it, where the date has passed and nothing has been recorded against
#: it, is the most useful thing a twin can raise — it is the one question only it knows to ask.
CHASE_AFTER_DAYS = 0

#: How long a standing claim goes unmentioned before the twin asks what happened to it. Shorter
#: than the settlement horizon on purpose: the point is to catch the thing while it is still
#: live, not to collect evidence after the fact.
NUDGE_AFTER_DAYS = 3

#: After this long with no contact at all, the twin says so. Silence that is never named is
#: indistinguishable from a service that stopped running.
QUIET_AFTER_DAYS = 7


def _now() -> datetime:
    return datetime.now(timezone.utc)


def build(
    twin: dict[str, Any],
    core: dict[str, str],
    *,
    due: list[dict[str, Any]],
    unanswered: list[dict[str, Any]],
    last_contact: datetime | None,
    has_material: bool = True,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """What the twin would raise now, or None when there is nothing.

    Two shapes come back. Most are a situation to judge (``kind`` absent) and go through the
    ordinary pipeline. One is a request for material (``kind: "material"``), which is not a
    judgment at all and must not be sealed as one: there is no claim in "please show me
    something", and recording one would put a guess in the ledger that can never be settled.

    Returning None is the common case and the important one. A twin that always finds
    something to say is a twin nobody believes, so the caller treats None as "stay quiet"
    rather than as a failure, and the scheduler simply tries again later.
    """
    now = now or _now()
    profile = twin.get("profile") or {}
    resident = (twin.get("resident_context") or "").strip()

    if last_contact and (now - last_contact) < timedelta(hours=MIN_GAP_HOURS):
        return None

    # ① Something it committed to has come due. Only the twin knows this, which is exactly
    #    why it is worth an interruption.
    if due:
        oldest = min(due, key=lambda j: j["due_at"])
        days = max(0, (now - _aware(oldest["due_at"])).days)
        return _situation(
            resident,
            t("self.due.text", conclusion=oldest["conclusion"], days=days, count=len(due)),
            trigger="own_commitment_due",
            basis=t("self.due.basis", count=len(due)),
            no_intervention=t("self.due.no_intervention"),
            judgment_id=oldest["judgment_id"],
        )

    # ② It said something and nothing has moved since. Not due yet, so there is nothing to
    #    settle — but a standing claim nobody has reacted to is the thing to raise while it is
    #    still live.
    stale = [j for j in unanswered
             if (now - _aware(j["created_at"])) >= timedelta(days=NUDGE_AFTER_DAYS)]
    if stale:
        latest = max(stale, key=lambda j: j["created_at"])
        days = (now - _aware(latest["created_at"])).days
        return _situation(
            resident,
            t("self.stale.text", conclusion=latest["conclusion"], days=days),
            trigger="no_movement",
            basis=t("self.stale.basis", days=days),
            no_intervention=t("self.stale.no_intervention"),
            judgment_id=latest["judgment_id"],
        )

    current = (profile.get("current_thing") or "").strip()
    since = _days_since(last_contact or twin.get("created_at"), now)

    # ③ It has been given nothing of theirs to look at. Then the thing to do is ask for
    #    material, not manufacture a judgment out of a profile — a twin whose first act is to
    #    pronounce on someone it knows nothing about is guessing, and the person can tell.
    #    Asking is also the only move here that changes the situation.
    #
    #    This used to sit below the branch that judges the sentence they typed at
    #    registration, which made it unreachable: that sentence is always there, so the twin
    #    judged from it forever and never once asked for anything. The order is the claim.
    #    A sentence about the work is not the work, and the twin has to say so before it
    #    starts pronouncing on a paraphrase of it.
    if not has_material:
        return {
            "kind": "material",
            "question": (
                t("self.material.question_first", about=_about(profile))
                if since <= 1
                else t("self.material.question_later", days=since)
            ),
            "why": t("self.material.why"),
            "options": t("self.material.options"),
        }

    # ④ It has material, and the thing they told us at registration is the most concrete
    #    thing they have said about where they are, so it is what it raises.
    if current:
        return _situation(
            resident,
            t("self.current_thing.text", thing=current, question=core["question"], days=since),
            trigger="first_thing_on_their_mind",
            basis=t("self.current_thing.basis", days=since),
            no_intervention=t("self.current_thing.no_intervention"),
        )

    # ⑤ They gave it something and still nothing has come of it, or they have gone quiet.
    if last_contact is None or since >= QUIET_AFTER_DAYS:
        return _situation(
            resident,
            t("self.nothing_yet.text", days=since, question=core["question"]),
            trigger="nothing_to_go_on",
            basis=t("self.nothing_yet.basis"),
            no_intervention=t("self.nothing_yet.no_intervention"),
        )
    return None


def _about(profile: dict[str, Any]) -> str:
    return str(profile.get("about") or "").strip()


def _situation(
    resident: str, line: str, *, trigger: str, basis: str, no_intervention: str,
    judgment_id: str | None = None,
) -> dict[str, Any]:
    return {
        "state_text": f"{resident}\n\n{line}".strip() if resident else line,
        "features": {
            "basis": basis,
            "no_intervention": no_intervention,
            "self_written": True,
            **({"about_judgment": judgment_id} if judgment_id else {}),
        },
        "trigger": trigger,
    }


def _aware(moment: Any) -> datetime:
    if isinstance(moment, datetime):
        return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)
    return datetime.fromisoformat(str(moment).replace("Z", "+00:00"))


def _days_since(moment: Any, now: datetime) -> int:
    if moment is None:
        return 0
    return max(0, (now - _aware(moment)).days)
