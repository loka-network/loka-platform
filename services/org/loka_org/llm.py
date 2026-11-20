"""The model, over any OpenAI-compatible endpoint — or none.

Reads the same variables as the twin and the platform's model gateway, so pointing this service
at the model side is the same act as pointing any other service at it. With no endpoint, there
is no model: generating from a sentence is then refused with a reason, never faked — an
organisation built from a guess at what the sentence meant is worse than being asked for the
departments directly.
"""

from __future__ import annotations

import os
from collections.abc import Callable

Complete = Callable[[str, str], str]


def build_completer() -> tuple[Complete | None, str | None]:
    """A ``complete(system, user) -> text`` function and the model name, or (None, None)."""
    base = os.getenv("LOKA_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if not base:
        return None, None
    model = (
        os.getenv("LOKA_LLM_MODEL_ORG")
        or os.getenv("LOKA_LLM_MODEL")
        # twin.env names the model only for the judge when it points at our own model or the
        # gateway; without this the org service would ask that same endpoint for a model it
        # does not serve.
        or os.getenv("LOKA_LLM_MODEL_JUDGE")
        or os.getenv("OPENAI_MODEL")
        or "Qwen3-4B"
    )
    key = os.getenv("LOKA_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
    url = f"{base.rstrip('/')}/chat/completions"

    def complete(system: str, user: str) -> str:
        import httpx

        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.0,
                "max_tokens": 3000,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=120.0,
        )
        response.raise_for_status()
        content = (response.json()["choices"][0]["message"].get("content") or "").strip()
        if not content:
            raise RuntimeError(f"{model} returned no content")
        return content

    return complete, model
