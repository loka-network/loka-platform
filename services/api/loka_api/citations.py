"""Checking a citation against the paper it cites, rather than against a list of titles.

`/scientist/material` answers whether a citation resolves — whether we hold the paper at all.
That is a check on the identifier. It says nothing about the sentence attached to it, and the
sentence is where the failure ttr.md keeps describing actually lives:

    引用只能来自输入里给的材料,原样带回其标识。
    查到哪篇、哪句话,原样带回标识。**查不到就写"不知道",不要用推测填上。**
    ⭐ 引文不是测量 …… 这类数字**不是编的,是检索到的**。

A citation that resolves to a real paper, attached to a claim that paper does not make, passes
every identifier check there is. So does a figure attributed to a passage that does not contain
it — and that one is worse, because a retrieved number carries the authority of a real source.

Three checks here, and the choice of which three is the point. Each is exact:

  1. **Does the cited passage exist?** Our corpus is chunked, and every chunk already carries a
     `chunk_id`, so `paper_id#chunk_id` is a real address that either resolves or does not.
  2. **Does a quoted number appear in the extracted text of the passage it is attributed to?**
     Literal — and named for what it searched. Figures are images and are not extracted, and
     papers do render data tables as figures: one paper here carries two full data tables and
     two R² values inside PNGs, none of which appear in its extracted text. So absence is
     reported as "not in the extracted text", never as "not in the paper".
  3. **How much of the claim's vocabulary appears in the passage?** Reported as a proportion with
     the words that are missing, and deliberately **not** turned into a verdict.

The third is not a verdict because it cannot honestly be one. A claim can be a fair paraphrase
sharing few words, and it can share most of its words while saying the opposite. Scoring it and
calling the result "grounded" would certify something this code cannot see — the failure mode
the whole contract is written against. So it is evidence for a reader, labelled as such.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

#: Extracted-text layers, in the order they are searched. A paper may sit in more than one.
LAYERS = ("biologist", "chemist", "ai-expert")

_WORD = re.compile(r"[a-z0-9]+")

#: Words that carry no evidential weight, so their presence or absence says nothing about
#: whether a passage supports a claim. Kept short on purpose: a long list starts deciding what
#: counts as content.
_STOP = frozenset("""
a an the and or but if of to in on at by for with from as is are was were be been being it its
this that these those we our they their he she his her not no than then there here which who
whom whose what when where how why can could may might must shall should will would do does did
have has had also such very more most some any each all both other same so too only just
""".split())


def slug(paper_id: str) -> str:
    """``arxiv:2409.20227v1`` → ``arxiv_2409.20227v1``, the name its file is stored under."""
    return paper_id.replace(":", "_").replace("/", "_")


def _read(path: str) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _flatten_table(row: dict[str, Any]) -> dict[str, Any]:
    """Turn an extracted table into something searchable, keeping its own address.

    Tables are stored differently from prose — ``rows`` as a nested list, addressed by
    ``table_id`` rather than ``chunk_id`` — so a checker written for prose reads nothing from
    them at all. That is not a missing check but a wrong verdict: 9,770 of the figures in this
    corpus appear only in a table and nowhere in the body text, across 122 papers, and every one
    of them would have come back "not in source". Falsely accusing a correct citation of being
    fabricated is worse than not checking, because the check is trusted.
    """
    cells = [str(c) for r in row.get("rows") or [] for c in r]
    text = " ".join(
        part for part in
        [row.get("label") or "", row.get("caption") or "", " ".join(cells)]
        if part
    )
    return {**row, "chunk_id": row.get("table_id") or row.get("chunk_id"), "text": text,
            "is_table": True}


def _flatten_figure(row: dict[str, Any]) -> dict[str, Any]:
    """A vector figure's typeset text, kept addressable and kept apart.

    Not a reading of a picture: ``pdftotext`` returns the characters the author typeset, the way
    extracting prose from LaTeX does. So it is as reliable as the prose extraction — and still
    filed as its own evidence class, because a number printed inside a plot is not the same
    statement as a number the authors wrote in a sentence, and the caller should get to decide
    what weight that carries.
    """
    text = " ".join(part for part in [row.get("label") or "", row.get("text") or ""] if part)
    return {**row, "chunk_id": row.get("figure_id") or row.get("chunk_id"), "text": text,
            "is_figure": True}


def _flatten_ocr(row: dict[str, Any]) -> dict[str, Any]:
    """A raster figure as an engine read it — kept apart from every other layer.

    Not the same kind of thing as ``figure_vector``. That is typeset text taken out losslessly;
    this is a reading of a picture, and the same engine that recovered a data table's cells also
    produced ``00000.0000000000000``. A misread number is indistinguishable in a response from a
    real one, so the class, the engine and its confidence all travel with the record and the
    verdict never says "present" without saying "read from an image".
    """
    text = " ".join(part for part in [row.get("label") or "", row.get("text") or ""] if part)
    return {**row, "chunk_id": row.get("figure_id") or row.get("chunk_id"), "text": text,
            "is_ocr": True}


def load_chunks(paper_id: str, root: str | None = None) -> list[dict[str, Any]] | None:
    """Every extracted passage of one paper — prose and tables both — or ``None`` if absent.

    ``None`` and ``[]`` are different answers and the caller acts on the difference: text we do
    not hold is a declared gap, while a paper whose extraction produced nothing is a fact about
    the extraction. Merging them would turn the first into a silent pass.
    """
    root = root or os.getenv("LOKA_PAPERS", "")
    if not root:
        return None
    name = f"{slug(paper_id)}.jsonl"
    chunks: list[dict[str, Any]] = []
    found = False
    for layer in LAYERS:
        prose = os.path.join(root, layer, "text", name)
        if os.path.exists(prose):
            found = True
            chunks.extend(_read(prose))
        tables = os.path.join(root, layer, "tables", name)
        if os.path.exists(tables):
            found = True
            chunks.extend(_flatten_table(r) for r in _read(tables))
        figures = os.path.join(root, layer, "figures", name)
        if os.path.exists(figures):
            found = True
            chunks.extend(_flatten_figure(r) for r in _read(figures))
        # Last, so every other layer is preferred to a reading of a picture.
        ocr = os.path.join(root, layer, "figures_ocr", name)
        if os.path.exists(ocr):
            found = True
            chunks.extend(_flatten_ocr(r) for r in _read(ocr))
        if found:
            # One layer is enough; a paper filed under two roles holds the same extraction in
            # both, and reading the second would double every passage.
            break
    return chunks if found else None


def _redistributable(chunk: dict[str, Any]) -> bool:
    """Whether this passage's paper may be passed on, per the flag the extraction recorded.

    Opt-in: ``unknown`` is not permission. 169 of 316 entries are marked yes and every one of
    them is CC BY; the rest are CC BY-NC-ND or carry no stated licence, and an unstated licence
    is not a permissive one.
    """
    return str(chunk.get("redistributable") or "").strip().lower() == "yes"


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 2]


def _number_forms(value: Any) -> list[str]:
    """The ways one figure gets written, so a real match is not missed on formatting alone.

    Only trailing zeros are added — 66.4 is also searched for as "66.40" — and nothing is ever
    shortened. The first version used ``:.1f`` and ``:.2f``, which *truncate*: 0.6347 was also
    searched for as "0.6", and "0.6" occurs inside almost every decimal in a paper. That turned
    a figure which appears nowhere in the text into `number_present` — certifying a fabricated
    quotation, which is the one direction this check must never fail in.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return [str(value)] if value is not None else []
    text = repr(number)
    forms = {text}
    if number == int(number):
        forms.add(str(int(number)))
        forms.add(f"{int(number)}.0")
    if "." in text:
        decimals = len(text.split(".", 1)[1])
        # Trailing zeros only: 6.5 also as 6.50 and 6.500. Never fewer digits than given.
        for extra in (1, 2):
            forms.add(f"{number:.{decimals + extra}f}")
    return sorted(forms)


def _occurs(form: str, text: str) -> bool:
    """Whether a numeric form appears as a whole number rather than inside a longer one.

    Substring matching is what let "0.63" be found inside "0.6347" and inside "10.6300". A digit
    or a decimal point on either side means this is a different number, and treating it as the
    same one is a false confirmation — worse here than a miss, because the check is what a
    reader leans on to believe a quotation.
    """
    return re.search(rf"(?<![\d.]){re.escape(form)}(?![\d.])", text) is not None


def verify(
    claim: str = "",
    *,
    paper_id: str = "",
    passage_id: str = "",
    quoted_value: Any = None,
    root: str | None = None,
) -> dict[str, Any]:
    """Check one citation against the text of the paper it names.

    ``passage_id`` may be given as ``paper_id#chunk_id``, which is the address our corpus already
    supports — every extracted chunk carries a ``chunk_id``.
    """
    if passage_id and not paper_id:
        paper_id = passage_id.split("#", 1)[0]
    chunk_id = passage_id.split("#", 1)[1] if "#" in (passage_id or "") else ""

    chunks = load_chunks(paper_id, root)
    if chunks is None:
        return {
            "paper_id": paper_id, "passage_id": passage_id or None,
            "text_available": False,
            #: Not a failure of the citation. 147 of our 316 entries are licensed such that the
            #: text does not travel, and integration §〇 counts a declared gap as a valid output
            #: where a sentence written to cover it does not.
            "gap": "the extracted text for this paper is not in this deployment",
            "verdict": "unverifiable",
        }
    if not chunks:
        return {
            "paper_id": paper_id, "passage_id": passage_id or None,
            "text_available": True, "n_chunks": 0,
            "gap": "extraction produced no text for this paper",
            "verdict": "unverifiable",
        }

    # 1 — does the named passage exist?
    passage = None
    if chunk_id:
        passage = next((c for c in chunks if c.get("chunk_id") == chunk_id), None)
        if passage is None:
            return {
                "paper_id": paper_id, "passage_id": passage_id,
                "text_available": True, "n_chunks": len(chunks),
                "passage_exists": False,
                #: The paper is real and the passage is not. A citation that names a passage
                #: nobody can open is the shape a fabricated reference takes once identifiers
                #: are required — the paper checks out, so nothing else is looked at.
                "verdict": "passage_not_found",
            }

    searched = [passage] if passage else chunks
    result: dict[str, Any] = {
        "paper_id": paper_id,
        "passage_id": passage_id or None,
        "text_available": True,
        "n_chunks": len(chunks),
        "passage_exists": True if passage else None,
        "title": chunks[0].get("title"),
        "licence": chunks[0].get("license") or None,
    }

    # 2 — is a quoted figure actually in the text it is attributed to? Literal, and decisive.
    if quoted_value is not None:
        forms = _number_forms(quoted_value)
        hit = next(
            (c for c in searched if any(_occurs(f, c.get("text") or "") for f in forms)), None
        )
        result["quoted_value"] = quoted_value
        result["searched_as"] = forms
        result["number_found"] = hit is not None
        # Figures are searched last, so a hit in prose or a table is preferred to one in a plot.
        
        if hit is not None:
            result["found_in_chunk"] = hit.get("chunk_id")
            result["found_in_section"] = hit.get("section_path")
        if hit is not None and hit.get("is_ocr"):
            result["verdict"] = "number_read_from_image"
            #: Deliberately not "present". The engine read a picture, and it does invent tokens;
            #: naming the verdict after the act rather than the outcome is what keeps a reader
            #: from taking it for a confirmation.
            result["evidence_layer"] = "figure_ocr"
            result["figure"] = hit.get("filename")
            result["engine"] = hit.get("engine")
            result["ocr_confidence"] = hit.get("confidence")
            result["note"] = (
                "recognised by OCR in a raster figure. This is a reading of an image, not an "
                "extraction: the engine can misread, and a misread number looks exactly like a "
                "real one. Weigh it accordingly, or ask for the figure"
            )
        elif hit is not None and hit.get("is_figure"):
            result["verdict"] = "number_present_in_figure"
            #: Its own class, as agreed. The text is typeset rather than read off a picture, so
            #: it is not a guess — but a value printed inside a plot is not the same statement as
            #: one written in a sentence, and the caller decides what that is worth.
            result["evidence_layer"] = "figure_vector"
            result["figure"] = hit.get("filename")
            result["note"] = (
                "found in a vector figure's typeset text, not in the prose or tables. Extracted "
                "with pdftotext rather than read from an image, so it is not a guess — but it is "
                "reported as its own class rather than as a body-text confirmation"
            )
        elif hit is not None:
            result["verdict"] = "number_present"
            result["evidence_layer"] = "table" if hit.get("is_table") else "prose"
        else:
            result["verdict"] = "not_in_extracted_text"
        if hit is None:
            #: Named for what was actually searched, not for what a reader would like it to
            #: mean. "Not in the paper" is a claim this cannot support: the extraction covers
            #: prose and tables, and a paper's figures are images. Checked directly on one
            #: paper — its scatter-plot R² values (0.6347, 0.6965) and two full data tables
            #: rendered as PNGs appear nowhere in the extracted text, and a citation to any of
            #: them is a correct citation this check cannot confirm.
            result["why"] = (
                "the figure does not appear in the extracted prose, tables, or vector-figure "
                "text it is attributed to. Still not a finding that the paper does not contain "
                "it: raster figures are images and are not read"
            )
            result["not_searched"] = (
                "nothing — prose, tables, vector figures and OCR of raster figures were all "
                "searched"
            )
        return result

    # 3 — vocabulary overlap. Evidence for a reader, never a verdict.
    if claim:
        want = _content_words(claim)
        best, best_score, missing = None, 0.0, want
        for chunk in searched:
            have = set(_content_words(chunk.get("text") or ""))
            if not want:
                break
            found = [w for w in want if w in have]
            score = len(found) / len(want)
            if score > best_score:
                best, best_score = chunk, score
                missing = [w for w in want if w not in have]
        result["claim_words"] = len(want)
        result["overlap"] = round(best_score, 4)
        result["absent_words"] = sorted(set(missing))[:20]
        if best is not None:
            result["closest_chunk"] = best.get("chunk_id")
            result["closest_section"] = best.get("section_path")
            # The excerpt is returned only where the licence permits redistribution. A verdict is
            # ours to give — it is a statement about the paper, not the paper — but 600 characters
            # of a CC BY-NC-ND article sent over an API is the paper, in the part that matters.
            # 147 of 316 entries are licensed that way, and they are exactly the ones we may read
            # and may not pass on. Where the excerpt is withheld the location still comes back,
            # which is what a reader needs to go and look.
            if _redistributable(best):
                result["closest_text"] = (best.get("text") or "")[:600]
            else:
                result["closest_text"] = None
                result["excerpt_withheld"] = (
                    "the licence on this paper does not permit redistribution, so the passage "
                    "text is not returned. Its location is, and the verdict is unaffected"
                )
        #: Stated rather than implied, and it is the honest limit of this check. A fair
        #: paraphrase can share few words; a claim can share most of its words with a passage
        #: that says the opposite. Calling a proportion "grounded" would certify what this code
        #: cannot see.
        result["verdict"] = "overlap_reported"
        result["note"] = (
            "vocabulary overlap with the closest passage, for a reader to judge. Not a finding "
            "that the passage supports the claim, and not a finding that it does not"
        )
        return result

    result["verdict"] = "paper_found"
    return result


def verify_many(items: list[dict[str, Any]], root: str | None = None) -> dict[str, Any]:
    """Check a batch, and report the counts that a reader acts on."""
    checked = [
        verify(
            item.get("claim", ""),
            paper_id=item.get("paper_id", ""),
            passage_id=item.get("passage_id", ""),
            quoted_value=item.get("quoted_value"),
            root=root,
        )
        for item in items
    ]
    verdicts: dict[str, int] = {}
    for entry in checked:
        verdicts[entry["verdict"]] = verdicts.get(entry["verdict"], 0) + 1
    return {
        "checked": checked,
        "n": len(checked),
        "verdicts": verdicts,
        #: The two that mean something went wrong, separated from the ones that mean we could
        #: not look. "We do not hold the text" is not a finding about the citation.
        #: Not "refuted" — "not found in what we can read". A passage that does not exist is a
        #: firm finding; a figure absent from the extracted text is not, because figures are not
        #: extracted. Merging them would let this report accuse a correct citation.
        "n_not_found": verdicts.get("not_in_extracted_text", 0)
        + verdicts.get("passage_not_found", 0),
        "n_unverifiable": verdicts.get("unverifiable", 0),
    }
