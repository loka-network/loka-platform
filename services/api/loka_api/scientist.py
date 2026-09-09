"""The evaluation role contract of ttr.md, served as admissibility rather than as prose.

What this module answers is not "what is the number" but "may this number enter a report" — and
it answers it by evaluating scientist-v1, not by restating it. Three sentences of ttr.md decide
the shape:

    判定由代码依据冻结口径完成
    缺一项即拒收
    这个错不会报错

The last one is the reason any of this exists. Almost every failure the specification names is
one that raises no error: a pocket-mean-of-means differs from a per-molecule mean by tenths of a
point and carries a sample size, a source, and full traceability; a number quoted out of the
supplied material passes every "numbers must be traceable" check while having no n, no protocol
and no tool version; a sentence written to fill an unsupplied field reads exactly like a
measured one. None of these are caught by looking harder at the output. They are caught by the
output having a shape that cannot express them.

Deliberately absent: any computation of a chemistry or docking figure. ttr.md §十 puts deciding
a disposition outside every role, and integration §〇 says declaring ❌ is a valid answer and
"比做出一个看起来像的结果好得多". We check numbers; we do not produce them.
"""

from __future__ import annotations

import os
import re
from typing import Any

CONTRACT = "scientist-v1"

# ── The integer codes scientist-v1 uses ──────────────────────────────────────────────────
# The ontology encodes these enumerations as integers because a norm condition compares
# numerically. The names are what a caller sends; the codes are what the contract reads. Keeping
# the mapping here, beside the checker, means a caller never has to know the encoding — and an
# unrecognised name is reported rather than silently coerced, since a value quietly mapped to a
# default is the exact failure mode ttr.md §四 三 names.

ROLE = {"target_scientist": 1, "chemist": 2, "ai_expert": 3}
ROLE_ENTITY = {"target_scientist": "TargetScientist", "chemist": "Chemist", "ai_expert": "AIExpert"}
STATISTIC = {"median": 1, "per_molecule_mean": 2, "count": 3, "pocket_mean_of_means": 4, "mean": 5}
RULER = {"parses": 1, "crystal_stats": 2}
EVIDENCE_CLASS = {"ours_measured": 1, "external_measured": 2, "paper": 3, "derived": 4}
DENOMINATOR_BASIS = {"crystal_ligand": 1, "known_actives": 2}
TARGET_TYPE = {
    "SINGLE PROTEIN": 1,
    "PROTEIN COMPLEX": 2,
    "PROTEIN FAMILY": 3,
    "other": 4,
}
JUDGMENT_MODE = {"material_review": 1, "consultation": 2}

_ENUMS: dict[str, dict[str, int]] = {
    "role": ROLE,
    "statistic": STATISTIC,
    "ruler": RULER,
    "evidence_class": EVIDENCE_CLASS,
    "denominator_basis": DENOMINATOR_BASIS,
    "target_type": TARGET_TYPE,
    "mode": JUDGMENT_MODE,
}


def encode(payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Turn the caller's names into the contract's codes, naming anything unrecognised.

    An unknown enumeration value is returned as a rejection rather than dropped or defaulted.
    A field silently set to a default is indistinguishable from one that was measured, which is
    what makes it dangerous: it does not fail, it just answers slightly wrong every time.
    """
    values: dict[str, Any] = {}
    rejected: list[dict[str, Any]] = []
    for key, value in payload.items():
        table = _ENUMS.get(key)
        if table is None or not isinstance(value, str):
            values[key] = value
            continue
        code = table.get(value)
        if code is None:
            rejected.append({"field": key, "given": value, "allowed": sorted(table)})
        else:
            values[key] = code
    return values, rejected


# ── The two conjunctions the condition language cannot express ───────────────────────────
# A norm's condition reads exactly one attribute, so a four-part requirement has to arrive
# already reduced to a single field. Reducing it here, from the parts the caller supplies, keeps
# the caller from having to compute the contract's own logic — and keeps the reduction in one
# place where it can be read against the specification.


def ours_claim_supported(record: dict[str, Any], calibration_version_given: str) -> dict[str, Any]:
    """The four conditions of ttr.md §三 ⭐, evaluated rather than asserted.

    ours_measured means "measured under this protocol, on the given input, reproducible by the
    client" — not "whoever pressed compute". Where a condition cannot be established the answer
    is that it is unsupported, which downgrades the record to external_measured. That direction
    costs the number a little weight; the other mixes an irreproducible figure into measurements
    and raises no error, which is what discipline one exists to prevent.
    """
    claims_ours = record.get("evidence_class") == EVIDENCE_CLASS["ours_measured"]
    if not claims_ours:
        return {"supported": 1, "claims_ours": False, "conditions": {}}

    conditions = {
        "calibration_version_matches": bool(
            record.get("calibration_version")
            and record["calibration_version"] == calibration_version_given
        ),
        "input_was_clients_data": bool(record.get("input_was_clients_data")),
        "tool_version_pinned": bool(str(record.get("tool_version") or "").strip()),
        "reproducible_by_client": bool(record.get("reproducible_by_client")),
    }
    unmet = sorted(k for k, ok in conditions.items() if not ok)
    return {
        "supported": 0 if unmet else 1,
        "claims_ours": True,
        "conditions": conditions,
        "unmet": unmet,
        "downgrade_to": "external_measured" if unmet else None,
    }


def disposition_authorized(output: dict[str, Any]) -> dict[str, Any]:
    """Whether a stated disposition rests on a signed threshold (ttr.md §十).

    Where the threshold is unsigned, ttr.md is explicit that emitting the number flagged for
    human reading *is* the successful outcome — so no disposition and an unsigned threshold are
    both authorized states, and only stating one against an unsigned threshold is not.
    """
    stated = bool(str(output.get("disposition") or "").strip())
    signed = bool(output.get("threshold_signed"))
    if not stated:
        return {"authorized": 1, "disposition_stated": False}
    return {
        "authorized": 1 if signed else 0,
        "disposition_stated": True,
        "threshold_signed": signed,
        "correct_output_instead": None
        if signed
        else "the number, flagged needs_human_read — ttr.md counts that as success",
    }


# ── Evaluating the contract ──────────────────────────────────────────────────────────────

#: A resolved norm condition, which the loader has already substituted for its named predicate.
_CONDITION = re.compile(r"^\s*([A-Za-z_]\w*)\s*(>=|<=|==|!=|>|<)\s*(-?\d+(?:\.\d+)?)\s*$")
_OPS = {
    ">=": lambda a, b: a >= b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    "<": lambda a, b: a < b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def _condition_holds(condition: str, values: dict[str, Any]) -> tuple[bool | None, str]:
    """Whether a norm's condition holds in these values. ``None`` where it cannot be read.

    Unreadable is reported as unreadable, never as satisfied and never as unsatisfied, because
    either would be this code deciding something it cannot see. Load-time check R11 already
    guarantees the attribute is declared on the act's participants, so the remaining case is a
    caller who did not supply it.
    """
    if not condition:
        return True, "unconditional"
    m = _CONDITION.match(condition)
    if not m:
        return None, f"condition {condition!r} is not of a readable shape"
    name, op, threshold = m.group(1), m.group(2), float(m.group(3))
    if name not in values:
        return None, f"{name!r} was not supplied"
    try:
        observed = float(values[name])
    except (TypeError, ValueError):
        return None, f"{name}={values[name]!r} is not a number"
    return bool(_OPS[op](observed, threshold)), f"{name}={observed} vs {op} {threshold}"


def check_norms(engine: Any, action: str, values: dict[str, Any]) -> dict[str, Any]:
    """Every norm scientist-v1 declares over this act, evaluated against these values.

    Forbidden norms whose condition holds are violations. Mandatory norms are reported as
    obligations rather than checked: not performing an obliged act is the violation, and a single
    act's payload cannot show whether it happened. Saying so is the honest return; folding them
    into the pass count would report an obligation as satisfied on no evidence.
    """
    violations, satisfied, unreadable, obligations = [], [], [], []
    for norm in engine.norms_for(action):
        status = str(getattr(norm.status, "value", norm.status))
        if status == "mandatory":
            obligations.append({"norm": norm.name, "why": _why(norm)})
            continue
        holds, detail = _condition_holds(norm.when, values)
        entry = {"norm": norm.name, "condition": norm.when, "detail": detail}
        if holds is None:
            unreadable.append(entry)
        elif holds and status == "forbidden":
            violations.append({**entry, "why": _why(norm)})
        else:
            satisfied.append(entry)
    return {
        "action": action,
        "violations": violations,
        "satisfied": satisfied,
        "unreadable": unreadable,
        "obligations": obligations,
    }


def _why(norm: Any) -> str:
    return " ".join((getattr(norm, "rationale", "") or "").split())


def check_record(engine: Any, entity: str, values: dict[str, Any]) -> dict[str, Any]:
    """Whether these values are a complete instance of the entity the contract names.

    The required-field list is not written here. It is read off the ontology, which is where
    ttr.md §三's eight mandatory fields are declared — so one place decides what a usable number
    is, and a reviewer checks the contract rather than the endpoint.
    """
    declared = engine.properties_of(entity)
    required = {name for name, prop in declared.items() if prop.required}
    present = {k for k, v in values.items() if v is not None}
    missing = sorted(required - present)
    unknown = sorted(set(values) - set(declared))
    return {
        "entity": entity,
        "complete": not missing,
        "missing_required": missing,
        "not_declared": unknown,
        "required": sorted(required),
    }


def check_authority(engine: Any, verb: str, role: str, target_entity: str) -> dict[str, Any]:
    """Whether this role may perform this act at all.

    Not a rule that rejects the act — the absence of a signature in which this role is the
    subject. ttr.md §一 B 档 is the case it protects: whoever holds the cheminformatics tools is
    the most likely to offer a view on the contact metric in passing, and there is no sentence
    scientist-v1 can write in which a Chemist defines what counts as real contact.

    A verb the contract does not declare is reported as ``unknown_verb``, not as a refusal. Both
    would otherwise come back as "not admitted", and they are opposite situations: one is the
    contract working, the other is a caller naming an act that does not exist — most likely a
    typo, which would then read as a governance decision.
    """
    agent = ROLE_ENTITY.get(role)
    if agent is None:
        return {
            "admitted": False, "code": "unknown_role",
            "reason": f"unknown role {role!r}", "allowed": sorted(ROLE),
        }

    #: Verbs are held upper-cased in V; the signature syntax writes them lower-case.
    declared = {c.verb for c in engine.ontology.constraints}
    canonical = verb.upper()
    if canonical not in declared:
        return {
            "admitted": False, "code": "unknown_verb", "verb": verb,
            "reason": f"{verb!r} is not an act scientist-v1 declares",
            "declared": sorted(v.lower() for v in declared),
        }

    check = engine.check_binding(canonical, agent, target_entity)
    ok = bool(getattr(check, "ok", False))
    return {
        "admitted": ok,
        "code": None if ok else "not_in_this_role",
        "verb": verb,
        "role": role,
        "agent_type": agent,
        "target": target_entity,
        "rule": getattr(check, "rule", None),
        "reason": getattr(check, "reason", None),
    }


def check_output(
    engine: Any,
    *,
    role: str,
    output_class: str = "measurement",
    calibration_version_given: str | None = None,
    output: dict[str, Any] | None = None,
    measurements: list[dict[str, Any]] | None = None,
    quoted_numbers: list[dict[str, Any]] | None = None,
    target_ref: dict[str, Any] | None = None,
    citations: list[str] | None = None,
) -> dict[str, Any]:
    """Whether one output may enter a report, and where it fails if not.

    The one thing this must never answer is "looks fine". Nearly every failure ttr.md names
    raises no error on its own, so the return is a verdict with the failing rule named — and a
    condition that could not be read is reported as unreadable rather than counted as a pass.

    Lives here rather than in the endpoint because the drafting loop checks its own output with
    it. A second copy of this logic would be a second copy of the contract, which is the drift
    discipline two forbids for exactly the reason that applies here: it would not raise an error.
    """
    output = dict(output or {})
    measurements = list(measurements or [])
    quoted_numbers = list(quoted_numbers or [])
    given = calibration_version_given

    output_values, rejected = encode({**output, "role": role})
    findings: list[dict[str, Any]] = [
        {"kind": "unrecognised_value", **r} for r in rejected
    ]

    # The two conjunctions the condition language cannot express, reduced from what the caller
    # supplied rather than taken on trust.
    authorized = disposition_authorized(output)
    output_values["disposition_authorized"] = authorized["authorized"]
    output_values.setdefault(
        "calibration_echoed",
        1 if given is not None and output.get("calibration_version") == given else 0,
    )

    is_judgment = output_class == "judgment"
    entity = "JudgmentOutput" if is_judgment else "MeasurementOutput"
    act = "PublishJudgment" if is_judgment else "PublishMeasurement"
    if is_judgment:
        output_values["measurement_rows"] = len(measurements)

    record = check_record(engine, entity, output_values)
    norms = check_norms(engine, act, output_values)

    # Each numeric record on its own — the eight mandatory fields, and the evidence class it
    # claims. ours_measured is not accepted as stated; the four conditions are evaluated.
    checked_measurements = []
    for raw in measurements:
        values, bad = encode(raw)
        claim = ours_claim_supported(
            {**values,
             "calibration_version": raw.get("calibration_version",
                                            output.get("calibration_version"))},
            given,
        )
        values["ours_claim_supported"] = claim["supported"]
        checked_measurements.append({
            "measurement_id": raw.get("measurement_id"),
            "unrecognised_values": bad,
            "completeness": check_record(engine, "Measurement", values),
            "ours_claim": claim,
            "norms": check_norms(engine, "ReportNumber", values),
            "metric_value_norms": check_norms(engine, "ReportMetricValue", values),
        })

    quoted = [
        {
            "quote_id": q.get("quote_id"),
            "completeness": check_record(engine, "QuotedNumber", encode(q)[0]),
            "norms": check_norms(engine, "QuoteNumber", encode(q)[0]),
        }
        for q in quoted_numbers
    ]

    target = None
    if target_ref is not None:
        values, _ = encode(target_ref)
        values.setdefault(
            "target_type_warned",
            1 if values.get("target_type", 1) == 1 else int(bool(target_ref.get("warning"))),
        )
        target = {
            "completeness": check_record(engine, "TargetRef", values),
            "echo_norms": check_norms(engine, "EchoTarget", values),
            "activity_norms": check_norms(engine, "ReadActivityData", values),
        }

    material = resolve_material(citations, load_registry()) if citations else None

    def failed(block: dict[str, Any]) -> list[str]:
        return [v["norm"] for v in block.get("violations", [])]

    blocking: list[str] = list(failed(norms))
    for m in checked_measurements:
        blocking += failed(m["norms"]) + failed(m["metric_value_norms"])
        blocking += [f"missing:{f}" for f in m["completeness"]["missing_required"]]
    for q in quoted:
        blocking += failed(q["norms"])
    if target:
        blocking += failed(target["echo_norms"]) + failed(target["activity_norms"])
    blocking += [f"missing:{f}" for f in record["missing_required"]]

    unreadable = list(norms["unreadable"])
    for m in checked_measurements:
        unreadable += m["norms"]["unreadable"] + m["metric_value_norms"]["unreadable"]

    return {
        "contract": CONTRACT,
        "ontology_version": engine.version,
        "admissible": not blocking and not findings,
        "blocking": sorted(set(blocking)),
        "findings": findings,
        "output_class": output_class,
        "role": role,
        "output": {"completeness": record, "norms": norms, "disposition": authorized},
        "measurements": checked_measurements,
        "quoted_numbers": quoted,
        "target_ref": target,
        "material": material,
        #: Conditions that could not be read. Reported rather than folded into the verdict:
        #: an unsupplied attribute is a gap in the input, not a rule that passed.
        "unreadable_conditions": unreadable,
    }


# ── The falsifier, in the shape ttr.md §三 requires ──────────────────────────────────────
# The earlier subject-less form — "<name> <op> <number>" — is what ttr.md calls insufficient:
# it cannot write "these two lie within the same band", and that is the mechanism against a
# condition true by construction. So the condition is subject-qualified, and both sides may name
# a (subject, metric) pair.

#: Ops whose right-hand side is a bare threshold.
_THRESHOLD_OPS = {"at_least", "below"}
#: Ops that compare two subjects, and so need a tolerance band alongside. ttr.md §四 requires
#: every guardrail to state an explicit band rather than "must not get worse", which is why a
#: missing tolerance is unevaluable rather than defaulted to zero.
_COMPARATIVE_OPS = {"within_of", "exceeds_by"}
#: Compares two subjects directly, no band.
_DIRECT_OPS = {"better_than"}
FALSIFIER_OPS = sorted(_THRESHOLD_OPS | _COMPARATIVE_OPS | _DIRECT_OPS)


def evaluate_falsifier(falsifier: Any, observations: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a subject-qualified falsification condition against observed values.

    This is the step that keeps the arrangement from being a report generator: ttr.md §九 says
    the condition is genuinely consumed — "证伪条件不是交差字段" — evaluated by code once the
    numbers exist, with the verdict written into the record.

    ``observations`` is keyed by subject, each holding that subject's metrics. A condition that
    cannot be read comes back unevaluable, with no ``falsified`` key at all: neither satisfied
    nor refuted, because both would be this code deciding something it cannot see.
    """
    def unevaluable(reason: str, **extra: Any) -> dict[str, Any]:
        return {"falsifier": falsifier, "evaluable": False, "reason": reason, **extra}

    if not isinstance(falsifier, dict):
        return unevaluable(
            "expected an object of the form "
            '{"a": [subject, metric], "op": …, "b_or_threshold": number | [subject, metric]}'
        )
    op = falsifier.get("op")
    if op not in FALSIFIER_OPS:
        return unevaluable(f"unknown op {op!r}", allowed=FALSIFIER_OPS)

    a_ref = falsifier.get("a")
    left = _read_ref(a_ref, observations)
    if left is None:
        return unevaluable(f"could not read a={a_ref!r}", supplied=_supplied(observations))

    rhs = falsifier.get("b_or_threshold")
    if op in _THRESHOLD_OPS:
        if isinstance(rhs, (list, tuple)):
            return unevaluable(f"op {op!r} takes a numeric threshold, not a subject reference")
        try:
            threshold = float(rhs)
        except (TypeError, ValueError):
            return unevaluable(f"b_or_threshold={rhs!r} is not a number")
        falsified = left >= threshold if op == "at_least" else left < threshold
        return {
            "falsifier": falsifier, "evaluable": True,
            "observed": {"a": left}, "threshold": threshold, "falsified": bool(falsified),
        }

    right = _read_ref(rhs, observations)
    if right is None:
        return unevaluable(
            f"op {op!r} compares two subjects; could not read b={rhs!r}",
            supplied=_supplied(observations),
        )
    if op in _DIRECT_OPS:
        return {
            "falsifier": falsifier, "evaluable": True,
            "observed": {"a": left, "b": right}, "falsified": bool(left > right),
        }

    tolerance = falsifier.get("tolerance")
    if tolerance is None:
        return unevaluable(
            f"op {op!r} needs an explicit tolerance band alongside the two subjects; "
            "ttr.md §四 requires a stated band rather than an implicit zero"
        )
    try:
        band = float(tolerance)
    except (TypeError, ValueError):
        return unevaluable(f"tolerance={tolerance!r} is not a number")
    falsified = abs(left - right) <= band if op == "within_of" else (left - right) >= band
    return {
        "falsifier": falsifier, "evaluable": True,
        "observed": {"a": left, "b": right}, "tolerance": band, "falsified": bool(falsified),
    }


def _read_ref(ref: Any, observations: dict[str, Any]) -> float | None:
    """Read a [subject, metric] pair out of the observations, or None if it is not there."""
    if not isinstance(ref, (list, tuple)) or len(ref) != 2:
        return None
    subject, metric = str(ref[0]), str(ref[1])
    holder = observations.get(subject)
    if not isinstance(holder, dict) or metric not in holder:
        return None
    try:
        return float(holder[metric])
    except (TypeError, ValueError):
        return None


def _supplied(observations: dict[str, Any]) -> dict[str, list[str]]:
    return {
        subject: sorted(metrics)
        for subject, metrics in observations.items()
        if isinstance(metrics, dict)
    }


# ── Material, and the gap our licence leaves ─────────────────────────────────────────────

_ID_COLUMNS = ("paper_id", "doi", "arxiv_id", "pmcid")


def load_registry(root: str | None = None) -> dict[str, dict[str, str]]:
    """Every paper the corpus holds, keyed by each identifier that resolves to it."""
    root = root or os.getenv("LOKA_PAPERS", "")
    if not root:
        return {}
    path = os.path.join(root, "_index", "registry.tsv")
    if not os.path.exists(path):
        return {}
    out: dict[str, dict[str, str]] = {}
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            # strict=False deliberately: a row whose trailing columns are empty comes back
            # short, and dropping the absent tail is right — the columns we read are named.
            row = dict(zip(header, line.rstrip("\n").split("\t"), strict=False))
            for column in _ID_COLUMNS:
                key = (row.get(column) or "").strip()
                if key:
                    out[key.lower()] = row
    return out


def resolve_material(citations: list[str], registry: dict[str, dict[str, str]]) -> dict[str, Any]:
    """Resolve cited material, separating "not held" from "held but not shippable".

    Two different answers that a single boolean would merge. 169 of our 316 registry entries are
    CC BY and travel with the container; the other 147 are CC BY-NC-ND or of unstated licence and
    do not. For those the citation still resolves off registry metadata, and the missing full
    text is returned as a declared gap — which integration §〇 says is a valid output, where a
    sentence written to cover it is not.
    """
    resolved, unresolved = [], []
    for c in citations:
        row = registry.get(str(c).strip().lower())
        if row is None:
            unresolved.append(c)
            continue
        shippable = (row.get("redistributable") or "").strip().lower() == "yes"
        resolved.append({
            "cited_as": c,
            "paper_id": row.get("paper_id"),
            "title": row.get("title"),
            "licence": row.get("license") or None,
            "fulltext_available": shippable,
            "source_mode": "our_material" if shippable else "our_material_metadata_only",
            "gap": None if shippable else "licence_not_redistributable",
        })
    with_text = [r for r in resolved if r["fulltext_available"]]
    return {
        #: Said explicitly, because an unmounted registry and a genuinely unknown citation
        #: produce the same empty result otherwise — and "we do not hold this paper" is a very
        #: different statement from "nothing was configured to look in".
        "registry_loaded": bool(registry),
        "resolved": resolved,
        "unresolved": unresolved,
        "n_resolved": len(resolved),
        "n_unresolved": len(unresolved),
        "n_fulltext_available": len(with_text),
        "n_metadata_only": len(resolved) - len(with_text),
        "registry_size": len(registry),
    }
