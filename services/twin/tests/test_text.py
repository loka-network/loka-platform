"""The locale bundle, and the two ways it can quietly break.

Moving every sentence this service says out of the modules bought English code and cost a
guarantee: a string that was a literal could not be misspelled into nothing, and a key can. So
the first test reads every ``t("...")`` out of the source and looks each one up. A typo now
fails here rather than rendering "tone.ask.hedg" to someone mid-sentence, or — worse — raising
a KeyError inside a request that had already charged for a model call.

The second is the packaging check that the migrations needed first: a bundle present in the
source tree and absent from the wheel passes every test under ``pip install -e`` and kills the
container on import.
"""

from __future__ import annotations

import json
import pathlib
import re

import pytest
from loka_twin import text

#: Only literal keys can be checked this way, which is why the code uses literals. Two call
#: sites build a key from a variable — the stage level and the tone — and both are covered by
#: parametrised tests below instead.
_CALL = re.compile(r"""\bt\(\s*["']([a-z0-9_.]+)["']""", re.I)

_PACKAGE = pathlib.Path(text.__file__).parent


def _keys_used() -> set[str]:
    found: set[str] = set()
    for path in _PACKAGE.rglob("*.py"):
        found |= set(_CALL.findall(path.read_text(encoding="utf-8")))
    return found


def test_every_key_the_code_asks_for_exists() -> None:
    used = _keys_used()
    assert len(used) > 40, "the scan found almost nothing; the regex has stopped matching"
    missing = []
    for key in sorted(used):
        try:
            text.t(key)
        except KeyError:
            missing.append(key)
    assert not missing, f"keys used in code but absent from the bundle: {missing}"


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_every_stage_has_its_wording(level: int) -> None:
    """Built as f"stage.{level}", so the scan above cannot see them."""
    copy = text.t(f"stage.{level}")
    assert {"name", "says", "next_step"} <= set(copy)


@pytest.mark.parametrize("tone", ["assert", "ask"])
def test_every_spoken_tone_has_a_sentence_shape(tone: str) -> None:
    """Built as f"utterance.{tone}", likewise."""
    template = text.t(f"utterance.{tone}")
    assert "{conclusion}" in template and "{stake}" in template


def test_a_missing_key_raises_rather_than_rendering_itself() -> None:
    """Falling back to the key would put "tone.ask.hedge" on someone's screen."""
    with pytest.raises(KeyError):
        text.t("tone.this_does_not_exist")


def test_placeholders_are_filled() -> None:
    assert "{spoken}" not in text.t("tone.cap_reached", spoken=3)
    assert "3" in text.t("tone.cap_reached", spoken=3)


def test_the_bundle_ships_with_the_package() -> None:
    """The failure the migrations hit first: present in the tree, absent from the wheel, so
    every test passes under an editable install and the container dies on import."""
    assert text.DEFAULT_LOCALE in text.available()
    path = _PACKAGE / "locales" / f"{text.DEFAULT_LOCALE}.json"
    assert path.exists()
    with open(path, encoding="utf-8") as fh:
        bundle = json.load(fh)
    assert bundle["abstain"]

    pyproject = _PACKAGE.parent / "pyproject.toml"
    if pyproject.exists():        # absent when the tests run against an installed wheel
        assert "locales/*.json" in pyproject.read_text(encoding="utf-8")


def test_an_unknown_locale_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOKA_TWIN_LOCALE", "kl_KL")
    text._bundle.cache_clear()
    try:
        with pytest.raises(FileNotFoundError):
            text.t("abstain")
    finally:
        monkeypatch.delenv("LOKA_TWIN_LOCALE", raising=False)
        text._bundle.cache_clear()


def test_no_chinese_is_left_in_the_python() -> None:
    """The point of the whole move: the code is English and the content is data."""
    han = re.compile(r"[一-鿿]")
    offenders = [
        f"{path.relative_to(_PACKAGE)}:{number}"
        for path in sorted(_PACKAGE.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if han.search(line)
    ]
    assert not offenders, f"content left in the source: {offenders}"


def test_the_locale_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    assert text.locale() == text.DEFAULT_LOCALE
    monkeypatch.setenv("LOKA_TWIN_LOCALE", "xx_XX")
    assert text.locale() == "xx_XX"
    monkeypatch.delenv("LOKA_TWIN_LOCALE")
