"""Calling the model, with the reply held to a JSON schema when the backend can do that.

A backend with ``complete_json`` (the twin's ChatBackend: vLLM structured output, falling back
to a plain call on servers without it) is asked for the schema; anything else gets ``complete``.
Either way the caller parses the reply the same way, so a model that ignores the schema is
still read, and a model that keeps to it cannot break the parse.
"""

from __future__ import annotations

from typing import Any


def ask(backend: Any, system: str, user: str,
        schema: dict[str, Any] | None = None) -> tuple[str, int, int] | None:
    if backend is None:
        return None
    if schema is not None and hasattr(backend, "complete_json"):
        return backend.complete_json(system, user, schema)
    return backend.complete(system, user)


def obj(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": properties,
            "required": required if required is not None else list(properties),
            "additionalProperties": False}


STR = {"type": "string"}
NUM = {"type": "number"}
BOOL = {"type": "boolean"}


def arr(item: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": item}


def nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}
