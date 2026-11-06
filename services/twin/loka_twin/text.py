"""Every word this service says, and every word it says to a model.

The code is English; the content is not, and it is not the code's business what language it
is. A twin talks to one person in their language, and the product's whole claim — that it
sounds like a colleague rather than a notifications pipeline — lives in those sentences. They
belong in a file someone can edit and translate without opening a module.

Two kinds of string live here and both are content:

    copy      what the user reads: tones, silences, questions, screens
    prompts   what the model reads

Prompts are included deliberately. A prompt is not configuration, it is the instruction that
produces the twin's voice, and asking a model in English to answer in Chinese is a worse
instruction than asking it in Chinese. Keeping them beside the copy is also what makes a
second language one file rather than a search through eight modules.

Lookup is by dotted key and a missing key raises rather than falling back silently. Silence
would ship a screen reading "tone.ask.hedge" to a user, and a KeyError at import or in a test
is the cheaper way to find out.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

#: Shipped as package data beside the migrations. The default is the language the product was
#: designed in; another one is another file, not another branch.
DEFAULT_LOCALE = "zh_CN"

_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "locales")


def locale() -> str:
    return os.getenv("LOKA_TWIN_LOCALE") or DEFAULT_LOCALE


@lru_cache(maxsize=8)
def _bundle(name: str) -> dict[str, Any]:
    path = os.path.join(_HERE, f"{name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no locale {name!r} in {_HERE}; set LOKA_TWIN_LOCALE to one that exists"
        )
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def t(key: str, **fields: Any) -> Any:
    """One string, or one structure, by dotted key.

    Returns whatever the bundle holds — a string, a list of options, a whole screen's worth of
    copy — because splitting "the four dilemmas" into twelve flat keys would put the structure
    of the content into the code that reads it. ``fields`` are applied with ``str.format`` when
    the value is a string, so a sentence keeps its placeholders where a translator can see them.
    """
    node: Any = _bundle(locale())
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"{key!r} is missing from locale {locale()!r}")
        node = node[part]
    if isinstance(node, str) and fields:
        return node.format(**fields)
    return node


def available() -> list[str]:
    """Which locales are installed. Used by /health, so a misconfigured one is visible."""
    if not os.path.isdir(_HERE):
        return []
    return sorted(f[:-5] for f in os.listdir(_HERE) if f.endswith(".json"))
