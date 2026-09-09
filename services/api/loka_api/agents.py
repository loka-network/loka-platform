"""The three roles as drafting agents, with the ontology holding the pen's boundaries.

ttr-integration.md §一 describes the integration as prompt-inlined — molecules, pocket contents,
material excerpts, the protocol rules and `calibration_version` all arrive inside one prompt —
and §〇 speaks of "你方的 agent". So a drafting half is expected. This is that half, and it is
built on one premise:

    **A language model will invent. The contract is what stops the invention from getting out.**

The client wrote the case themselves: 编一句"未见专利障碍"读起来毫无破绽,而它既不可回溯也不可
证伪. Handing ttr.md to a model and asking nicely produces fluent violations — a citation with no
passage, a number born in prose, an opinion with no falsifying condition, a chemist with a view
on the contact metric. None of those raise an error. All of them are refused by scientist-v1.

Two design choices follow, and they are the whole module:

**The prompt is generated from Ω, not written here.** Which acts this role may perform comes from
the authority matrix; which fields the output must carry comes from the entity's required
attributes; which rules it must not break comes from the norms over its publish act, quoted with
their own rationale. So changing the ontology changes what the agent is told, and the instruction
cannot drift from the enforcement — a drift that would, again, raise nothing.

**The draft is checked before it is returned, and a failing draft is returned as failing.** The
loop feeds the blocking rules back and asks again, a bounded number of times. When it still does
not pass, what comes back is the draft *with* its blocking list and `admissible: false`. It is
never presented as usable, and no field is quietly filled to make it pass — that would be this
module doing precisely what it exists to prevent.

Numbers are not the agent's to produce. ttr.md splits outputs into measurement and judgment, and
every measurement item is one we declared ❌; the agent drafts judgment-class output only, from
material the caller supplied. If it writes a number anyway, `JudgmentCarriesNoMeasurementRecords`
catches it — which is the demonstration, not a safety net bolted on afterwards.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from typing import Any

from . import scientist as S

#: How many times a draft may be sent back with its failures before we stop and hand over what
#: we have. Bounded because an unbounded loop against a model that cannot satisfy a rule is a
#: bill, not a strategy — and because the honest outcome of "it still does not pass" is to say so.
MAX_ATTEMPTS = 3

#: Token budget for one draft. The gateway raises it on its own when a reasoning model spends the
#: budget on its chain of thought before answering, so this is a floor rather than a ceiling.
_MAX_TOKENS = 4000


def role_contract(engine: Any, role: str, output_class: str = "judgment") -> dict[str, Any]:
    """What Ω says this role may do and must produce. Read, not written.

    Two lists, and the second is the one that matters: the acts this role has **no** signature
    for. ttr.md §一 B 档 names the failure it prevents — whoever holds the cheminformatics tools
    is the most likely to offer a view on the contact metric in passing — and a model asked to be
    helpful will do exactly that unless told, in the prompt, that it is not its judgement to make.
    """
    agent = S.ROLE_ENTITY.get(role)
    if agent is None:
        raise ValueError(f"unknown role {role!r}; expected one of {sorted(S.ROLE)}")

    may, may_not = [], []
    for action in engine.action_types():
        constraint = next(
            (c for c in engine.ontology.constraints if c.verb == action.verb), None
        )
        required = getattr(constraint, "agent_must_be", None)
        if required is None:
            continue
        entry = {"act": action.verb.lower(), "object": action.target}
        (may if engine.is_subtype(agent, required) or agent == required else may_not).append(
            {**entry, "belongs_to": required}
        )

    entity = "JudgmentOutput" if output_class == "judgment" else "MeasurementOutput"
    act = "PublishJudgment" if output_class == "judgment" else "PublishMeasurement"
    return {
        "role": role,
        "agent_type": agent,
        "may": may,
        "may_not": may_not,
        "output_entity": entity,
        "required_fields": sorted(
            name for name, prop in engine.properties_of(entity).items() if prop.required
        ),
        "rules": [
            {
                "name": n.name,
                "why": " ".join((n.rationale or "").split()),
            }
            for n in engine.norms_for(act)
        ],
        "enumerations": {
            k: sorted(v) for k, v in S._ENUMS.items() if k in ("role", "mode", "evidence_class")
        },
    }


def build_prompt(
    engine: Any,
    role: str,
    *,
    mode: str = "material_review",
    material: list[dict[str, Any]] | None = None,
    question: str = "",
    calibration_version: str = "",
    protocol_rules: str = "",
    output_class: str = "judgment",
) -> dict[str, str]:
    """The system and user messages, assembled from the contract and the caller's payload.

    Everything the model is allowed to use is in the user message. Nothing is fetched: §一 says
    你方不做任何文件读取或外部检索, and a retrieved fact is one the client cannot trace back.
    """
    contract = role_contract(engine, role, output_class)
    forbidden = "\n".join(
        f"  - {a['act']} — belongs to {a['belongs_to']}, not to you"
        for a in contract["may_not"]
    ) or "  (none)"
    rules = "\n".join(f"  - {r['name']}: {r['why']}" for r in contract["rules"])

    system = f"""You draft one output for the role `{role}` under contract {engine.version}.

You may perform these acts, and only these:
{chr(10).join(f"  - {a['act']} (on {a['object']})" for a in contract["may"]) or "  (none)"}

You may NOT perform these. They belong to other roles, and a view offered in passing is still
out of role:
{forbidden}

Your output MUST be a single JSON object with exactly these required fields:
{json.dumps(contract["required_fields"], ensure_ascii=False)}

Rules that will be checked, by name, before your output is accepted:
{rules}

Four things that will fail and that you cannot fix by writing more carefully:

  1. A claim with no passage identifier from the supplied material. If the material does not
     contain the answer, write "unknown" and say what range you searched. Do not infer it.
     Note what this means for `claims_are_anchored`: "the supplied material does not cover this,
     and here is what I read" IS an anchored claim — cite the passages you did read and set the
     flag to 1. The specification is explicit that unknown with the range searched is a valid
     output, so do not mark yourself unanchored merely because the answer is unknown. Set it to
     0 only if you have actually asserted something the passages do not support.
  2. A number that did not come from the input. Numbers born in prose are errors. Figures you
     read in the material go in `quoted_numbers` with their passage, never as measurements.
  3. An opinion with no `falsified_if`. A judgement that nothing could refute is not a judgement.
  4. An undefined degree word — "significantly better", "clearly improved" — with no stated
     criterion behind it.

Put the judgement itself in `finding`. `basis` is what supports it and `falsified_if` is what
would refute it; neither is the place for the substance. Where the material does not cover part
of what was asked, name that part in `uncovered` rather than working around it in prose.

Answer with the JSON object only. No commentary before or after it."""

    parts = [
        "calibration_version (echo this back verbatim, do not interpret): "
        f"{calibration_version}"
    ]
    if protocol_rules:
        parts.append(f"\nProtocol rules in force:\n{protocol_rules}")
    if question:
        parts.append(f"\nWhat is being asked:\n{question}")
    if material:
        parts.append("\nMaterial. These identifiers are the only ones you may cite:")
        for m in material:
            parts.append(f"\n[{m.get('passage_id')}]\n{m.get('text', '')}")
    else:
        parts.append(
            "\nNo material was supplied. Anything that would need it is `unknown` with the "
            "range searched — which is a valid answer here."
        )
    parts.append(f"\nmode: {mode}")
    return {"system": system, "user": "\n".join(parts)}


_JSON = re.compile(r"\{.*\}", re.S)


def parse_draft(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Read the model's reply as a JSON object, or say why it could not be read.

    A reply that will not parse is reported as unparseable. Reaching in to salvage fields from
    prose would produce an output whose provenance nobody could state — and it would look exactly
    like a clean one.
    """
    if not text or not text.strip():
        return None, "the model returned nothing"
    match = _JSON.search(text)
    if not match:
        return None, "no JSON object in the reply"
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return None, f"reply is not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, f"expected a JSON object, got {type(parsed).__name__}"
    return parsed, None


def _split(draft: dict[str, Any]) -> tuple[dict[str, Any], list, list, list]:
    """Separate the output-level fields from the three lists the contract checks separately."""
    measurements = draft.get("measurements") or []
    quoted = draft.get("quoted_numbers") or []
    citations = draft.get("citations") or []
    output = {
        k: v for k, v in draft.items()
        if k not in ("measurements", "quoted_numbers", "citations")
    }
    return output, list(measurements), list(quoted), list(citations)


def llm_available() -> bool:
    """Whether a model endpoint is configured. Absent, this refuses rather than pretends."""
    return bool(os.environ.get("LOKA_LLM_BASE_URL") or os.environ.get("LOKA_LLM_API_KEY"))


def llm_client_installed() -> bool:
    """Whether the client library is even present in this build.

    A separate question from whether an endpoint is configured, and the deployment showed why
    keeping them apart matters: the container image omits the client on purpose — that absence is
    what makes it unable to call out — while the environment variables were set. Configured and
    uninstallable is a real state, and it used to surface as a 500, which reads as "the service
    is broken" when the truth is "this image cannot draft, and that was the point".
    """
    return any(importlib.util.find_spec(m) is not None for m in ("openai", "anthropic"))


def draft_and_check(
    engine: Any,
    role: str,
    *,
    mode: str = "material_review",
    material: list[dict[str, Any]] | None = None,
    question: str = "",
    calibration_version: str = "",
    protocol_rules: str = "",
    output_class: str = "judgment",
    complete: Any = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, Any]:
    """Draft, check against the contract, feed the failures back, and stop when bounded.

    ``complete(system, user)`` returns the model's text. Injected so the loop can be exercised
    without a model — and so the container can point at whatever endpoint the client runs
    locally, which is what keeps the molecules from leaving their environment.

    What comes back is always the truth about the last attempt. A draft that never passed is
    returned with ``admissible: false`` and the rules it broke, because a drafting loop that
    quietly tidies its own output to get past the check is the failure this whole contract is
    written against — and it would raise nothing.
    """
    if complete is None:
        if not llm_client_installed():
            return {
                "drafted": False,
                "code": "no_llm_client_installed",
                "reason": (
                    "this build has no LLM client library, so no endpoint can be reached "
                    "whatever the environment says. That is deliberate in the delivered image: "
                    "the client's absence is what makes it unable to call out. Rebuild with "
                    "--build-arg LLM=1 to enable drafting, and note that doing so trades the "
                    "guarantee away"
                ),
                "configured": llm_available(),
                "role": role,
            }
        if not llm_available():
            return {
                "drafted": False,
                "code": "no_model_configured",
                "reason": (
                    "no LOKA_LLM_BASE_URL or LOKA_LLM_API_KEY is set. Point it at your own "
                    "model endpoint; nothing is drafted without one"
                ),
                "role": role,
            }
        try:
            complete = _default_completer()
        except Exception as exc:  # noqa: BLE001 — building the client is outside our control
            return {
                "drafted": False, "code": "llm_client_unavailable",
                "reason": f"{type(exc).__name__}: {exc}", "role": role,
            }

    prompt = build_prompt(
        engine, role, mode=mode, material=material, question=question,
        calibration_version=calibration_version, protocol_rules=protocol_rules,
        output_class=output_class,
    )
    attempts: list[dict[str, Any]] = []
    system, user = prompt["system"], prompt["user"]
    # Bound up front: every attempt may fail to parse, and that path has to report itself rather
    # than raise. A crash here would be indistinguishable, from the caller's side, from the
    # service being broken — when what actually happened is that the model did not answer in the
    # required shape, which is a finding about the model.
    draft: dict[str, Any] | None = None
    verdict: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            text = complete(system, user)
        except Exception as exc:  # noqa: BLE001 — the model endpoint is outside our control
            return {
                "drafted": False, "code": "model_call_failed",
                "reason": f"{type(exc).__name__}: {exc}", "role": role,
                "attempts": attempts,
            }

        draft, parse_error = parse_draft(text)
        if draft is None:
            attempts.append({"attempt": attempt, "parse_error": parse_error, "raw": text[:2000]})
            user = (
                f"{prompt['user']}\n\nYour previous reply could not be read: {parse_error}. "
                "Answer with the JSON object only."
            )
            continue

        output, measurements, quoted, citations = _split(draft)
        verdict = S.check_output(
            engine,
            role=role,
            output_class=output_class,
            calibration_version_given=calibration_version or None,
            output=output,
            measurements=measurements,
            quoted_numbers=quoted,
            citations=citations,
        )
        attempts.append({
            "attempt": attempt,
            "admissible": verdict["admissible"],
            "blocking": verdict["blocking"],
        })
        if verdict["admissible"]:
            return {
                "drafted": True, "admissible": True, "role": role,
                "attempts_used": attempt, "draft": draft, "check": verdict,
                "attempts": attempts,
            }

        # Hand the failures back by name and reason. The model is told what the contract says,
        # not how to satisfy it — a hint about which value would pass is how a checker starts
        # writing the answer it is meant to be checking.
        why = _explain(engine, output_class, verdict["blocking"])
        user = (
            f"{prompt['user']}\n\nYour previous draft was refused. Failing checks:\n{why}\n"
            "Correct these. Where the material does not support a field, write \"unknown\" and "
            "say what range you searched — that is accepted; inventing a value is not."
        )

    if draft is None:
        return {
            "drafted": False,
            "code": "unparseable_reply",
            "reason": (
                f"the model did not answer with a JSON object in {max_attempts} attempts. "
                "Reaching into prose for the fields would produce an output whose provenance "
                "nobody could state, and it would look exactly like a clean one"
            ),
            "role": role,
            "admissible": False,
            "attempts": attempts,
        }

    return {
        "drafted": True,
        #: False, and said plainly. The draft is handed over as it stands with the rules it
        #: broke, never dressed up as usable.
        "admissible": False,
        "role": role,
        "attempts_used": max_attempts,
        "draft": draft,
        "check": verdict,
        "attempts": attempts,
        "reason": f"the draft still failed the contract after {max_attempts} attempts",
    }


def _explain(engine: Any, output_class: str, blocking: list[str]) -> str:
    """Turn the blocking list into the contract's own words, so the retry is grounded in Ω."""
    act = "PublishJudgment" if output_class == "judgment" else "PublishMeasurement"
    rationales = {
        n.name: " ".join((n.rationale or "").split()) for n in engine.norms_for(act)
    }
    lines = []
    for item in blocking:
        if item.startswith("missing:"):
            lines.append(f"  - required field {item.split(':', 1)[1]!r} was absent")
        else:
            lines.append(f"  - {item}: {rationales.get(item, '(see the contract)')}")
    return "\n".join(lines)


def _default_completer():
    """A completer over whatever model endpoint is configured.

    Goes through the model gateway rather than reaching for a provider SDK directly, so the
    endpoint is configuration — ``LOKA_LLM_BASE_URL`` and friends. In a delivered container that
    matters more than usual: it can be pointed at the client's own local model, and then the
    material in the prompt never leaves their environment, which is the whole premise of
    integration §五.
    """
    from loka_serving import default_model, make_llm_client

    client = make_llm_client()
    model = default_model()

    def complete(system: str, user: str) -> str:
        reply = client.messages.create(
            model=model,
            max_tokens=_MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        blocks = getattr(reply, "content", None) or []
        return "".join(getattr(b, "text", "") or "" for b in blocks)

    return complete
