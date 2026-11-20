"""Embeddings, from any OpenAI-compatible ``/embeddings`` endpoint (bge-m3 served by vLLM or
TEI, by default). Optional: without ``LOKA_EMBED_URL`` recall runs on structure and BM25 alone,
and says so in /health rather than pretending to have a vector channel."""

from __future__ import annotations

import math
import os


class Embedder:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 15.0) -> None:
        self._base = base_url.rstrip("/")
        self.model = model
        self._key = api_key or "EMPTY"
        self._timeout = timeout

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []
        import httpx

        try:
            response = httpx.post(
                f"{self._base}/embeddings",
                headers={"Authorization": f"Bearer {self._key}"},
                json={"model": self.model, "input": texts},
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda d: d["index"])
            return [list(map(float, d["embedding"])) for d in data]
        except Exception:
            return None


def build_embedder() -> Embedder | None:
    url = os.getenv("LOKA_EMBED_URL")
    if not url:
        return None
    return Embedder(url, os.getenv("LOKA_EMBED_MODEL", "bge-m3"), os.getenv("LOKA_EMBED_KEY"))


def cosine(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
