"""Narrowing a candidate set by gate, and saying what each exclusion was for.

ttr.md §十 splits a word that otherwise hides two opposite things:

    收敛候选集(如把一批分子按门收到 top-N)  ✅ 是角色的事
    收敛到结论(判处置 / 算可行集)          ❌ 不是

This module does the first and refuses the second. The line between them is not the size of the
answer, it is where the threshold came from: a gate whose cut we chose is the entrance §十 calls
"事后挑口径的全部入口", and it would raise nothing — it would just decide, quietly and every
time, which molecules survive. So a threshold is required input, and a gate that does not state
the frozen protocol as its source does not run.

The other half is the reporting shape, and their own workflow document already fixes it:

    不达标的分子只标注、不删除。你能看到被筛掉的是什么、为什么,
    而不是拿到一份已经被悄悄裁剪过的名单。

So nothing is dropped. Every molecule comes back with a verdict, and every exclusion names the
gate that caused it and the two numbers involved. A count would say how many were removed; only
the names and the cut say whether removing them was right.

One thing this adds that the checking path could not: the size-matched subset. ttr.md fixes that
interval itself — heavy ∈ [20, 24], from the crystal ligands' median of 22 ± 2 — so it is the
one cut that does not need to be supplied, and given heavy_atom counts per molecule it becomes
computable here rather than merely checkable.
"""

from __future__ import annotations

from typing import Any

#: The one interval ttr.md fixes rather than leaving to the frozen protocol, stated twice in the
#: specification and both times with the reason: it is the only subset that separates "placed
#: more accurately" from "generated larger molecules".
SIZE_MATCHED = (20, 24)

#: Comparison operators a gate may use. Deliberately few, and each with an unambiguous direction,
#: so that "passed the gate" never depends on reading the operator the way the author meant it.
_OPS = {
    "at_most": lambda v, t: v <= t,
    "at_least": lambda v, t: v >= t,
    "below": lambda v, t: v < t,
    "above": lambda v, t: v > t,
    "equals": lambda v, t: v == t,
}
GATE_OPS = sorted(_OPS)


def check_gate(gate: dict[str, Any]) -> dict[str, Any]:
    """Whether this gate may be run at all.

    Three ways it may not, and they are kept apart because a caller does something different
    about each: the threshold is missing (supply it), the operator is unknown (a typo, most
    likely), or the threshold is not from the frozen protocol (a decision that is not ours).
    """
    problems: list[dict[str, Any]] = []
    gate_id = gate.get("gate_id") or "(unnamed)"

    if not str(gate.get("metric") or "").strip():
        problems.append({"code": "no_metric", "detail": "the gate does not say what it reads"})

    op = gate.get("op")
    if op not in _OPS:
        problems.append({"code": "unknown_op", "given": op, "allowed": GATE_OPS})

    if gate.get("threshold") is None:
        problems.append({
            "code": "no_threshold",
            "detail": "a gate with no cut is refused rather than run at a guess",
        })
    else:
        try:
            float(gate["threshold"])
        except (TypeError, ValueError):
            problems.append({"code": "threshold_not_a_number", "given": gate["threshold"]})

    if not gate.get("from_frozen_protocol"):
        problems.append({
            "code": "threshold_not_frozen",
            "norm": "TheThresholdIsNotOursToChoose",
            "detail": (
                "the gate does not state the frozen protocol as the source of its cut. "
                "ttr.md §十 puts fixing the protocol outside every role — a cut we supplied "
                "would decide which molecules survive, and would raise nothing"
            ),
            "supply": "from_frozen_protocol: true, and threshold_source naming where it is fixed",
        })
    elif not str(gate.get("threshold_source") or "").strip():
        problems.append({
            "code": "no_threshold_source",
            "detail": "the gate claims the frozen protocol but does not say where in it",
        })

    return {"gate_id": gate_id, "runnable": not problems, "problems": problems}


def _apply(gate: dict[str, Any], molecule: dict[str, Any]) -> dict[str, Any]:
    """One gate against one molecule.

    A molecule that does not carry the metric is ``unevaluable`` — neither passed nor excluded.
    Counting it as either would be this code deciding on a number it was never given, and the
    absent metric is a gap in the input that the caller can close.
    """
    metric = gate["metric"]
    if metric not in molecule or molecule[metric] is None:
        return {
            "gate_id": gate.get("gate_id"),
            "metric": metric,
            "evaluable": False,
            "reason": f"the molecule does not carry {metric!r}",
        }
    try:
        value = float(molecule[metric])
    except (TypeError, ValueError):
        return {
            "gate_id": gate.get("gate_id"), "metric": metric, "evaluable": False,
            "reason": f"{metric}={molecule[metric]!r} is not a number",
        }
    threshold = float(gate["threshold"])
    passed = _OPS[gate["op"]](value, threshold)
    return {
        "gate_id": gate.get("gate_id"),
        "metric": metric,
        "evaluable": True,
        "passed": bool(passed),
        "observed": value,
        "op": gate["op"],
        "threshold": threshold,
        #: The two numbers, side by side, so the exclusion can be checked at a glance. This is
        #: what a score cannot give: 4.9 is not checkable, "sa_score 4.9 at_most 4.5" is.
        "detail": f"{metric}={value} {gate['op']} {threshold}",
    }


def size_matched(molecule: dict[str, Any]) -> dict[str, Any]:
    """Whether the molecule falls in the mandatory size-matched interval, filtered both sides."""
    heavy = molecule.get("heavy_atoms")
    if heavy is None:
        return {"evaluable": False, "reason": "the molecule does not carry heavy_atoms"}
    try:
        n = float(heavy)
    except (TypeError, ValueError):
        return {"evaluable": False, "reason": f"heavy_atoms={heavy!r} is not a number"}
    low, high = SIZE_MATCHED
    return {
        "evaluable": True,
        "in_subset": bool(low <= n <= high),
        "heavy_atoms": n,
        "interval": [low, high],
    }


def screen(
    molecules: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    *,
    calibration_version_given: str | None = None,
    calibration_version_echoed: str | None = None,
) -> dict[str, Any]:
    """Put every molecule through every runnable gate, and account for all of them.

    Refuses as a whole if any gate is not runnable. Running the gates that happen to be valid and
    silently skipping the rest would produce a subset that looks like a screened set and is not —
    the shape ttr.md warns about throughout, where the wrong answer raises nothing.
    """
    gate_checks = [check_gate(g) for g in gates]
    unrunnable = [c for c in gate_checks if not c["runnable"]]
    if unrunnable or not gates:
        return {
            "screened": False,
            "reason": "no gates were supplied" if not gates else "a gate may not be run",
            "gates": gate_checks,
            #: Nothing is reported as passed or excluded here. A partial screen presented as a
            #: screen is worse than no screen: it narrows the set on some rule nobody stated.
            "molecules": [],
        }

    echoed = (
        calibration_version_given is None
        or calibration_version_echoed == calibration_version_given
    )

    results, kept, excluded = [], [], []
    for molecule in molecules:
        mid = molecule.get("molecule_id")
        verdicts = [_apply(g, molecule) for g in gates]
        blocking = [v for v in verdicts if v["evaluable"] and not v["passed"]]
        unevaluable = [v for v in verdicts if not v["evaluable"]]
        entry = {
            "molecule_id": mid,
            # Only a molecule that cleared every gate it could be judged on is kept, and any gate
            # it could not be judged on leaves it undecided rather than kept by default.
            "verdict": (
                "excluded" if blocking else "undecided" if unevaluable else "kept"
            ),
            "blocked_by": [
                {"gate_id": v["gate_id"], "detail": v["detail"]} for v in blocking
            ],
            "unevaluable": unevaluable,
            "size_matched": size_matched(molecule),
            "gates": verdicts,
        }
        results.append(entry)
        if blocking:
            excluded.append(mid)
        elif not unevaluable:
            kept.append(mid)
        # An undecided molecule joins neither list; it is counted on its own below.

    undecided = [r["molecule_id"] for r in results if r["verdict"] == "undecided"]
    in_subset = [
        r["molecule_id"] for r in results
        if r["size_matched"].get("in_subset") and r["verdict"] == "kept"
    ]

    return {
        "screened": True,
        "gates": gate_checks,
        "molecules": results,
        "arm": {
            "n_in": len(molecules),
            "n_kept": len(kept),
            "n_excluded": len(excluded),
            #: Reported separately rather than folded into either. A molecule whose metric was
            #: never supplied has not passed and has not failed, and putting it on either side
            #: would be a number this code invented.
            "n_undecided": len(undecided),
            "kept": kept,
            "excluded": excluded,
            "undecided": undecided,
            #: The mandatory companion subset, computed rather than merely checked — the one
            #: capability the per-molecule level adds over the checking path.
            "size_matched_subset": {
                "interval": list(SIZE_MATCHED),
                "n": len(in_subset),
                "molecule_ids": in_subset,
            },
            "exclusions_named": 1,
            "changed_main_result": 0,
        },
        "calibration_version_echoed": echoed,
        #: Stated rather than implied. ttr.md §十 admits narrowing the candidate set and refuses
        #: deciding a disposition, and the difference has to survive into the output — otherwise
        #: a reader takes "kept" for "recommended".
        "note": (
            "a parallel arm: these are the molecules that cleared the supplied gates, reported "
            "beside the full set and changing nothing about it. Not a disposition, not a "
            "recommendation, and not a ranking — no molecule here is said to be better than "
            "another"
        ),
    }
