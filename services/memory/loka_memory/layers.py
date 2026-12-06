"""Depth in the sea: which layer a kind lives on, and what that layer allows.

    L0  spray      raw records                         append-only, never a node
    L1  shallows   events: when, who, how it felt      fast decay
    L2  middle     facts, people, projects, concepts   medium decay
    L3  deep       judgments, tendencies               slow; reached by consolidation
    L4  seabed     values                              no decay; only the owner writes

A layer is a statement about change: how fast a thing fades, and who is allowed to change it.
Sinking (L1 -> L3 -> L4) is done by consolidation across scenes, never by one extraction;
surfacing is recall, and deep nodes surface as tone rather than as things to say.
"""

from __future__ import annotations

LAYER_OF = {
    "event": 1, "promise": 1, "mood": 1, "preference": 2,
    "person": 2, "project": 2, "topic": 2, "fact": 2, "concept": 2, "source": 2,
    "judgment": 3, "tendency": 3, "habit": 3, "decisiontrait": 3,
    "value": 4,
}

#: Not on a layer: the frontier, where what it does not know yet waits to be studied.
FRONTIER = "frontier"

#: Base daily decay rate per layer. L4 does not decay: a value is withdrawn by its owner, it
#: is not forgotten.
DECAY_BASE = {1: 0.05, 2: 0.012, 3: 0.003, 4: 0.0}

#: How private a kind is by default, for the disclosure check. A concept it read up on is
#: nobody's secret; a value someone holds is close to the most private thing there is.
PRIVACY_OF = {
    "concept": 0.0, "source": 0.0, "topic": 0.1, "project": 0.2, "person": 0.3,
    "fact": 0.3, "event": 0.4, "promise": 0.4, "judgment": 0.5, "tendency": 0.6, "value": 0.6,
    "mood": 1.0, "preference": 1.0, "habit": 1.0, "decisiontrait": 1.0,
}

#: Alignment with the 4-layer Temporal Profile schema (P_t) used by the behavioral prediction
#: pipeline: identity_attributes, long_term_dispositions, life_stage_attributes, situational_states.
PROFILE_LAYER_OF = {
    "mood": "situational_states",
    "preference": "long_term_dispositions",
    "habit": "long_term_dispositions",
    "decisiontrait": "long_term_dispositions",
    "tendency": "long_term_dispositions",
    "value": "long_term_dispositions",
    "project": "life_stage_attributes",
    "promise": "life_stage_attributes",
    "fact": "life_stage_attributes",
    "person": "identity_attributes",
}


def profile_layer_of(kind: str) -> str | None:
    """Which Temporal Profile layer (P_t) a sea node kind projects into, if any."""
    return PROFILE_LAYER_OF.get(kind)


def layer_of(kind: str) -> int | str:
    """A kind an owner added (a "仓位", a "客户") is something they know about: the middle."""
    if kind == "gap":
        return FRONTIER
    return LAYER_OF.get(kind, 2)


def is_deep(kind: str) -> bool:
    """Deep nodes shape how it speaks; they are not recited."""
    return LAYER_OF.get(kind, 0) >= 3
