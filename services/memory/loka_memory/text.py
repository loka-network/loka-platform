"""Small text helpers: normalising labels, tokenising for search, checking quotes, reading JSON
out of a model's reply."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

_PUNCT = re.compile(r"[\s　·•,，.。、:：;；!！?？'\"“”‘’()（）\[\]【】<>《》「」『』—\-_/\\|]+")
_HAN = re.compile(r"[一-鿿]+")
_LATIN = re.compile(r"[a-z0-9][a-z0-9.+#]*")


def nfkc(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


def norm_label(label: str) -> str:
    """The key two labels are the same thing by: case, width and punctuation do not count."""
    return _PUNCT.sub("", nfkc(label).lower())


#: Characters that carry no topic. A pair made only of these ("我的", "这个", "是不是") is
#: dropped, so it cannot outscore the words that matter. (After memory-sea's STOP_CHARS.)
STOP_CHARS = frozenset(
    "的了是在我他她你您们这那就都很也还又和与及而但所以因为如果个些什么怎么可以不没有一自己"
    "现在时候样东西事情吗呢吧啊哦呀嘛啦么嗯")


def tokens(text: str) -> list[str]:
    """Latin words, and Chinese as overlapping character pairs (plus single characters for
    one-character runs). Pairs because Chinese has no spaces and a two-character window is what
    most words are; good enough for ranking a few thousand nodes, which is all it is asked to do.
    """
    low = nfkc(text).lower()
    out = _LATIN.findall(low)
    for run in _HAN.findall(low):
        if len(run) == 1:
            if run not in STOP_CHARS:
                out.append(run)
            continue
        out.extend(pair for pair in (run[i:i + 2] for i in range(len(run) - 1))
                   if not (pair[0] in STOP_CHARS and pair[1] in STOP_CHARS))
    return out


def pair_similarity(a: str, b: str) -> float:
    """Jaccard over character pairs of the normalised strings: "is this the same thing said
    another way", for when there are no embeddings. (After memory-sea's bigramSimilarity.)"""
    x, y = norm_label(a), norm_label(b)
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    gx = {x[i:i + 2] for i in range(len(x) - 1)} or {x}
    gy = {y[i:i + 2] for i in range(len(y) - 1)} or {y}
    return len(gx & gy) / len(gx | gy)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", nfkc(text))


#: A quote shorter than this proves nothing. Shorter than the twin's learning.py (6) because a
#: chat line is short: "我在做 Loka" is the whole message and its own best evidence.
MIN_QUOTE = 4


def quote_in(quote: str, text: str) -> str | None:
    """The quote, if it really is in the text (ignoring whitespace and width), else None."""
    q = (quote or "").strip()
    if len(_squash(q)) < MIN_QUOTE:
        return None
    return q if _squash(q) in _squash(text) else None


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def parse_object(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    match = re.search(r"\{.*\}", _strip_think(text), re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def parse_array(text: str | None) -> list[Any]:
    if not text:
        return []
    match = re.search(r"\[.*\]", _strip_think(text), re.S)
    if not match:
        return []
    try:
        value = json.loads(match.group(0))
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return lo
