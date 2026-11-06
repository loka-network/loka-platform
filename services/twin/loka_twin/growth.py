"""How grown this twin is, and what that lets it do.

This replaces a fortnight-long silence that was wrong in two ways. It made a new user's first
screen an empty one, so the product looked broken on the day they signed up; and it threw away
the period when a twin has the most to learn and the cheapest way to learn it — asking.

Growth is therefore continuous and never finishes. There is no graduation day and no flag that
flips. What changes with the stage is *how the twin talks*, never whether it talks:

    0  刚认识   fewer than ENOUGH_TO_SPEAK settlements   asks; does not assert
    1  有点谱   up to ENOUGH_TO_TRUST                    speaks, every sentence hedged
    2  站得住   enough settlements and a usable curve    speaks plainly
    3  够格     the advising threshold                   can be quoted to someone else

The stage comes from evidence, not from the calendar. Days elapsed would be the wrong measure
in both directions: someone who feeds it fifty situations a day has taught it more in three days
than a fortnight of a quiet laptop ever would, and someone who opens their machine once a week
should not be told their twin is ready because a clock ran out.

The thresholds are the ones the rest of the service already uses — MIN_CALIBRATION_SAMPLES for
a curve worth applying, and the advising bar the record endpoint publishes — so a stage is a
reading of those numbers rather than a fourth opinion about them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .judge import MIN_CALIBRATION_SAMPLES

#: Below this it has not been right or wrong often enough for a claim to mean anything, so it
#: asks instead of claiming. Deliberately low: five settled guesses is a few days, not a phase.
ENOUGH_TO_SPEAK = 5
#: A curve fitted on fewer samples than this is not applied, so until then every sentence says
#: so. Same constant the calibrator uses; the stage does not get its own opinion.
ENOUGH_TO_TRUST = MIN_CALIBRATION_SAMPLES
#: What the record endpoint publishes as the bar for advising anyone else.
ENOUGH_TO_ADVISE = 50
MAX_ECE_TO_STAND = 0.12
MAX_ECE_TO_ADVISE = 0.08


@dataclass(frozen=True)
class Stage:
    level: int
    name: str
    #: What the twin is allowed to do at this level. Only ``can_assert`` gates behaviour; the
    #: rest is what the UI shows, and it is returned rather than derived in the front end so
    #: that "why is it only asking me things" has one answer everywhere.
    can_assert: bool
    can_advise_others: bool
    says: str
    #: The next thing that would move it up, phrased as the gap and not as a percentage.
    next_step: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def stage_of(settled: int, ece: float | None) -> Stage:
    """The stage, from settled count and calibration error alone.

    ``ece`` is None until a curve has been fitted, which is why it never blocks stage 1: a twin
    with eight settled guesses and no curve yet is further along than one with two, and saying
    otherwise would hold it silent for the wrong reason.
    """
    if settled >= ENOUGH_TO_ADVISE and ece is not None and ece <= MAX_ECE_TO_ADVISE:
        return Stage(
            level=3,
            name="够格",
            can_assert=True,
            can_advise_others=True,
            says="正常说，而且它的战绩可以给别人看",
            next_step="保持住——准确率掉下来会退回上一级",
        )
    if settled >= ENOUGH_TO_TRUST and ece is not None and ece <= MAX_ECE_TO_STAND:
        return Stage(
            level=2,
            name="站得住",
            can_assert=True,
            can_advise_others=False,
            says="正常说话，不再每句都提醒你它在学",
            next_step=f"再对账 {max(0, ENOUGH_TO_ADVISE - settled)} 条，"
                      f"把误差压到 {MAX_ECE_TO_ADVISE}，就能给别人当参考",
        )
    if settled >= ENOUGH_TO_SPEAK:
        return Stage(
            level=1,
            name="有点谱",
            can_assert=True,
            can_advise_others=False,
            says="敢下判断了，但每句都会说明它还在学",
            next_step=f"再对账 {max(0, ENOUGH_TO_TRUST - settled)} 条，它就不用每次都提醒你了",
        )
    return Stage(
        level=0,
        name="刚认识",
        can_assert=False,
        can_advise_others=False,
        says="它只问，不下判断——你回答一次，它就学一次",
        next_step=f"再对账 {max(0, ENOUGH_TO_SPEAK - settled)} 条，它就敢开口下判断了",
    )


def settled_total(stats: list[dict[str, Any]]) -> int:
    """Settlements across every domain.

    The stage is per twin and the record is per domain, on purpose. Being well calibrated about
    experiments says nothing about being well calibrated about trades, so the record refuses to
    average them — but how grown the twin is as a *conversational partner* is one thing, and it
    is the thing this number stands for.
    """
    return sum(int(s.get("settled") or 0) for s in stats)


def worst_ece(stats: list[dict[str, Any]], calibrations: dict[str, dict[str, Any]]) -> float | None:
    """The worst calibration error across domains, or None if nothing is fitted yet.

    The worst rather than the mean: a twin that is sharp about one thing and badly overconfident
    about another should be held at the pace of the thing it is worst at, because that is the
    one that will cost the user something.
    """
    errors = [
        c["ece"] for domain, c in calibrations.items()
        if c.get("ece") is not None and c.get("curve")
    ]
    return max(errors) if errors else None
