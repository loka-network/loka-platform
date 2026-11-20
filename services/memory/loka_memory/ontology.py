"""The sea's ontology: the vocabulary the extractor is shown, and the test its output must pass.

Both come from one file (``twin_sea.yaml``), which is the point the platform design makes about
model output in general: the prompt's vocabulary and the acceptance check are generated from the
same source, so they cannot drift apart. A kind or a relation that is not declared is not
"probably fine" -- it is refused, and the refusal is counted so a shadow run can show how often
the model reaches outside the contract.

Node kinds are the lower-cased entity names (``Person`` -> ``person``); everything is a subtype
of ``SeaNode``, so a relation declared on ``SeaNode`` admits any kind.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml
from loka_ontology import OntologyEngine, load_ontology, load_ontology_str

ROOT = "SeaNode"

#: Relations only the twin itself writes. The extractor is not shown them and may not propose
#: them: "this concept was learned from that page" is a fact about what the twin did, which a
#: model reading a chat message has no way to know.
SYSTEM_RELATIONS = frozenset(
    {"learned_from", "fills", "gap_of", "sank_from", "co_occurs"}
)

#: Kinds the extractor may create from what someone said. Tendencies and values are not here:
#: they are reached by consolidation across many scenes, never read off a single message. Gaps
#: and sources are made by the twin when it notices it does not know something or reads a page.
EXTRACTABLE_KINDS = ("person", "project", "topic", "concept", "event", "fact", "judgment",
                     "promise")


@dataclass(frozen=True)
class SeaSchema:
    engine: OntologyEngine
    #: Kinds this twin added on top of the base sea (approved by its owner), with the one-line
    #: description the extractor is shown for each.
    hints: dict[str, str] = field(default_factory=dict)

    def extractable(self) -> tuple[str, ...]:
        return (*EXTRACTABLE_KINDS, *self.hints)

    @property
    def version(self) -> str:
        return self.engine.version

    def kinds(self) -> list[str]:
        return sorted(
            name.lower() for name in self.engine.entity_types()
            if name != ROOT and self.engine.is_subtype(name, ROOT)
        )

    def entity(self, kind: str) -> str | None:
        for name in self.engine.entity_types():
            if name.lower() == kind and name != ROOT:
                return name
        return None

    def has_kind(self, kind: str) -> bool:
        return self.entity(kind) is not None

    def allows(self, rel: str, src_kind: str, dst_kind: str) -> bool:
        """Whether ``src -rel-> dst`` is declared, subtypes included."""
        src, dst = self.entity(src_kind), self.entity(dst_kind)
        if src is None or dst is None:
            return False
        return any(
            r.name == rel and self.engine.is_subtype(src, r.from_type)
            and self.engine.is_subtype(dst, r.to_type)
            for r in self.engine.relations()
        )

    def extractor_relations(self) -> list[tuple[str, str, str]]:
        """(relation, from kind, to kind) the extractor may propose."""
        return [
            (r.name, r.from_type.lower(), r.to_type.lower())
            for r in self.engine.relations()
            if r.name not in SYSTEM_RELATIONS and r.from_type != ROOT
        ]

    def forbids(self, action: str) -> str | None:
        """The rationale of a norm forbidding this action, if one does."""
        for norm in self.engine.norms_for(action):
            if norm.status == "forbidden":
                return norm.rationale or norm.name
        return None


def extend(base: SeaSchema, ext: dict[str, Any], *, twin_id: str) -> SeaSchema:
    """The base sea plus the kinds and relations one owner approved.

    The extension is merged into the base file's YAML and loaded through CΩ like the base: a
    type that names a property type Ω does not have, or a relation to a kind that does not
    exist, fails here -- at approval, not three weeks later inside an extraction.
    """
    with open(default_path(), encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    hints: dict[str, str] = {}
    for t in ext.get("types") or []:
        raw["entities"].append({"type": t["name"], "subtype_of": ROOT,
                                "properties": t.get("properties") or []})
        hints[t["name"].lower()] = t.get("hint") or t.get("label") or t["name"]
    raw["relations"].extend(ext.get("relations") or [])
    raw["version"] = f"{base.version}+{twin_id}.{ext.get('version', 0)}"
    onto = load_ontology_str(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    return SeaSchema(OntologyEngine(onto), hints)


def default_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin_sea.yaml")


@lru_cache(maxsize=4)
def load_schema(path: str | None = None) -> SeaSchema:
    """Load and CΩ-check the sea ontology. A malformed file fails here, at start-up."""
    return SeaSchema(OntologyEngine(load_ontology(path or default_path())))
