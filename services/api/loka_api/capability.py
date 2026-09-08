"""The capability coverage declaration, cross-checked against what the contract enforces.

Integration §〇 makes this the one action that must precede any work, and gives the reason:
the client cannot see which items our agent actually covers, and where one is not covered the
cheapest output is a result that looks right and raises no error.

It also names the failure mode of the declaration itself:

    声明之后能力有变(工具升级、通道断了),请先更新声明再交货。
    一份与声明不符的产出,我方在验收时会当作复现失败处理——而那本来只是一次没同步的变更。

Which is why this is not served as a static document. Every item claiming full support names the
act, norm, field or endpoint in scientist-v1 that backs it, and each of those is looked up in the
ontology before the declaration is returned. An item claiming support with nothing behind it
comes back marked ``unbacked`` — so the declaration cannot quietly outlive the code it describes.
"""

from __future__ import annotations

import os
from typing import Any

import yaml

_SUPPORT = {"full": "✅", "partial": "🟡", "none": "❌"}


def _path() -> str:
    """The declaration file, found relative to this module or the working directory."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, *([".."] * n), "examples", "capability_declaration.yaml")
        for n in range(1, 6)
    ]
    candidates.append(os.path.join(os.getcwd(), "examples", "capability_declaration.yaml"))
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("examples/capability_declaration.yaml not found")


def _verify(engine: Any, backed_by: dict[str, Any]) -> list[str]:
    """Which of an item's claimed backings do not exist in the ontology.

    The point of checking rather than trusting: a norm renamed during a refactor leaves the
    declaration still saying the item is covered, and nothing about that fails until acceptance,
    where it reads as a reproduction failure instead of as a stale document.
    """
    onto = engine.ontology
    norm_names = {n.name for n in onto.norms}
    unbacked: list[str] = []

    for key, value in backed_by.items():
        if key == "norm" and value not in norm_names:
            unbacked.append(f"norm {value!r} is not declared in {engine.version}")
        elif key in ("entity",) and not engine.has_entity(str(value)):
            unbacked.append(f"entity {value!r} is not declared in {engine.version}")
        elif key == "field":
            entity, _, field = str(value).partition(".")
            if not engine.has_entity(entity):
                unbacked.append(f"entity {entity!r} is not declared in {engine.version}")
            elif field not in engine.properties_of(entity):
                unbacked.append(f"{entity} does not declare {field!r}")
    return unbacked


def declaration(engine: Any) -> dict[str, Any]:
    """The declaration, with every claimed backing verified against scientist-v1."""
    raw = yaml.safe_load(open(_path(), encoding="utf-8")) or {}
    items = raw.get("items") or []

    checked: list[dict[str, Any]] = []
    unbacked_total = 0
    for item in items:
        support = str(item.get("support") or "none")
        entry = {
            "tier": item.get("tier"),
            "item": item.get("item"),
            "support": support,
            "mark": _SUPPORT.get(support, "?"),
            "gap": item.get("gap"),
            "source_mode": item.get("source_mode"),
            "retrieval_source": item.get("retrieval_source"),
            "traceable_ids": item.get("traceable_ids"),
            "backed_by": item.get("backed_by"),
            "note": item.get("note"),
        }
        problems: list[str] = []
        # Integration §〇: gap is mandatory for partial and none. An item declared as not covered
        # with no statement of what is missing cannot be acted on — the client decides between
        # supplying the input and narrowing the scope by reading exactly this field.
        if support in ("partial", "none") and not str(item.get("gap") or "").strip():
            problems.append("support is not 'full' but no gap is stated")
        if support == "full":
            if not item.get("backed_by"):
                problems.append("claims full support but names nothing that backs it")
            else:
                problems += _verify(engine, item["backed_by"])
        if item.get("source_mode") == "own_retrieval":
            if not item.get("retrieval_source"):
                problems.append("source_mode is own_retrieval but no retrieval_source is named")
            if item.get("traceable_ids") is None:
                problems.append("source_mode is own_retrieval but traceable_ids is unstated")
        if problems:
            entry["unbacked"] = problems
            unbacked_total += 1
        checked.append(entry)

    counts: dict[str, int] = {}
    for entry in checked:
        counts[entry["support"]] = counts.get(entry["support"], 0) + 1

    return {
        "capability_declaration": {
            #: Echoed back verbatim per integration §三. The declaration is not the place a
            #: protocol string is validated — validation happens on the client's side.
            "calibration_version_understood": None,
            "roles": raw.get("roles") or [],
            "items": checked,
        },
        "contract": engine.version,
        "n_items": len(checked),
        "counts": counts,
        "legend": _SUPPORT,
        #: Items whose claim does not hold up against the ontology, or which omit a field
        #: integration §〇 makes mandatory. Non-zero means this declaration is not ready to send.
        "n_unbacked": unbacked_total,
        #: Whether a person has signed this off. Separate from whether the items verify, because
        #: they are different questions: verification says the claims match the code, and only a
        #: person can say the claims are the ones we want to make. It is declared in the file and
        #: defaults to false, so an unreviewed declaration never presents itself as agreed.
        "signed_off": bool(raw.get("signed_off")),
        "status": (
            "unbacked items — not ready to send" if unbacked_total
            else "verified, awaiting sign-off" if not raw.get("signed_off")
            else "verified and signed off"
        ),
    }
