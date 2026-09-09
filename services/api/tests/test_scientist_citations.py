"""Checking a citation against the paper, not against a list of titles.

`/scientist/material` checks the identifier — do we hold this paper. These tests are about the
sentence attached to it, which is where the failure ttr.md keeps describing lives: a citation
that resolves to a real paper, carrying a claim that paper does not make, passes every
identifier check there is.
"""

from __future__ import annotations

import json

import pytest
from loka_api import citations as C

PAPER = "arxiv:1904.06517v2"

CHUNKS = [
    {
        "paper_id": PAPER, "chunk_id": "c-abstract", "section_path": "abstract",
        "title": "Improving detection of protein-ligand binding sites",
        "license": "cc by", "redistributable": "yes",
        "text": "Machine learning took bio- and cheminformatics by storm, providing new "
                "solutions for problems related to protein structure and interactions.",
    },
    {
        "paper_id": PAPER, "chunk_id": "c-results", "section_path": "Results",
        "title": "Improving detection of protein-ligand binding sites",
        "license": "cc by", "redistributable": "yes",
        "text": "The model reached a success rate of 34.4 on the held-out set, an improvement "
                "of 5.6 over the previous approach.",
    },
]


#: Tables are stored in their own layer, in their own shape — `rows` as a nested list, addressed
#: by `table_id` rather than `chunk_id`. A checker written for prose reads nothing from them.
TABLES = [
    {
        "paper_id": PAPER, "table_id": "t-1", "section_path": "Results",
        "title": "Improving detection of protein-ligand binding sites",
        "license": "cc by", "redistributable": "yes", "kind": "table_rows",
        "label": "Table 2", "caption": "Per-target success rates",
        "rows": [["Target", "Rate"], ["1a2b", "0.063"], ["3c4d", "0.118"]],
        "n_rows": 3,
    },
]


#: A vector figure's typeset text — pdftotext output, not a reading of a picture.
FIGURES = [
    {
        "paper_id": PAPER, "figure_id": "fig-001", "kind": "figure_vector",
        "filename": "figures/roc.pdf", "label": "roc", "section_path": "figure",
        "text": "ROC curve AUC = 0.8626 baseline 0.5000",
    },
]


#: A raster figure as an OCR engine read it. Not the same kind of record as FIGURES: that is
#: typeset text taken out losslessly, this is a reading of a picture.
OCR = [
    {
        "paper_id": PAPER, "figure_id": "ocr-001", "kind": "figure_ocr",
        "filename": "images/scatter.png", "label": "scatter", "section_path": "figure",
        "engine": "macos-vision", "confidence": 0.97,
        "text": "Test Set R2 = 0.7412 MAE = 1.08",
    },
]


@pytest.fixture()
def corpus(tmp_path):
    """A corpus in the layout the real one uses: {layer}/text/ and {layer}/tables/."""
    text = tmp_path / "biologist" / "text"
    text.mkdir(parents=True)
    (text / f"{C.slug(PAPER)}.jsonl").write_text(
        "\n".join(json.dumps(c) for c in CHUNKS), encoding="utf-8"
    )
    tables = tmp_path / "biologist" / "tables"
    tables.mkdir(parents=True)
    (tables / f"{C.slug(PAPER)}.jsonl").write_text(
        "\n".join(json.dumps(t) for t in TABLES), encoding="utf-8"
    )
    figures = tmp_path / "biologist" / "figures"
    figures.mkdir(parents=True)
    (figures / f"{C.slug(PAPER)}.jsonl").write_text(
        "\n".join(json.dumps(f) for f in FIGURES), encoding="utf-8"
    )
    ocr = tmp_path / "biologist" / "figures_ocr"
    ocr.mkdir(parents=True)
    (ocr / f"{C.slug(PAPER)}.jsonl").write_text(
        "\n".join(json.dumps(o) for o in OCR), encoding="utf-8"
    )
    return str(tmp_path)


# ── a quoted figure, checked literally ──────────────────────────────────────────────────

def test_a_figure_that_is_in_the_paper_is_found(corpus) -> None:
    out = C.verify(paper_id=PAPER, quoted_value=34.4, root=corpus)
    assert out["verdict"] == "number_present"
    assert out["found_in_chunk"] == "c-results"
    assert out["found_in_section"] == "Results"


def test_a_figure_that_is_not_in_the_paper_is_refuted(corpus) -> None:
    """The decisive check. ttr.md flags quoted numbers precisely because they are 不是编的,是
    检索到的 — a retrieved number carries the authority of a real source, so a figure attributed
    to a passage that does not contain it is the more dangerous direction, not the lesser one.
    """
    out = C.verify(paper_id=PAPER, quoted_value=99.7, root=corpus)
    assert out["verdict"] == "not_in_extracted_text"
    assert out["number_found"] is False


def test_an_integer_figure_is_matched_in_either_form(corpus) -> None:
    """34.4 written as 34.40, or 63.0 as 63. Narrow on purpose: matching 34.4 against "34"
    would find the figure in almost any paper and certify nothing.
    """
    out = C.verify(paper_id=PAPER, quoted_value=34.40, root=corpus)
    assert out["verdict"] == "number_present"
    assert "34.4" in out["searched_as"]


def test_the_search_is_confined_to_the_named_passage(corpus) -> None:
    """A figure in the paper but not in the passage it was attributed to is still refuted —
    otherwise "cited to passage X" would mean no more than "somewhere in this paper".
    """
    out = C.verify(
        paper_id=PAPER, passage_id=f"{PAPER}#c-abstract", quoted_value=34.4, root=corpus
    )
    assert out["verdict"] == "not_in_extracted_text"


# ── tables, where most of the figures actually are ──────────────────────────────────────

def test_a_figure_that_lives_only_in_a_table_is_found(corpus) -> None:
    """The correction that mattered most. Tables are a separate layer in a different shape, so a
    checker written for prose reads nothing from them — and in this corpus 9,770 figures across
    122 papers appear only in a table. Every one would have come back "not in source": a false
    accusation that a correct citation was fabricated, which is worse than not checking at all,
    because the check is trusted.
    """
    out = C.verify(paper_id=PAPER, quoted_value=0.063, root=corpus)
    assert out["verdict"] == "number_present"
    assert out["found_in_chunk"] == "t-1"


def test_a_table_is_addressable_by_its_own_id(corpus) -> None:
    """`paper_id#table_id` has to resolve like any other passage, or a claim cited to a table
    cannot be anchored at all."""
    out = C.verify(paper_id=PAPER, passage_id=f"{PAPER}#t-1", quoted_value=0.118, root=corpus)
    assert out["verdict"] == "number_present"


def test_a_figure_in_no_table_and_no_prose_is_still_refuted(corpus) -> None:
    """Widening where we look must not weaken the refusal."""
    out = C.verify(paper_id=PAPER, quoted_value=0.999, root=corpus)
    assert out["verdict"] == "not_in_extracted_text"


def test_a_shorter_form_does_not_match_inside_a_longer_number(corpus) -> None:
    """The false confirmation. The first version searched 0.6347 also as "0.6" and "0.63" — the
    :.1f and :.2f forms truncate — and "0.63" occurs inside almost every decimal in a paper. A
    figure appearing nowhere in the text came back number_present, certifying a fabricated
    quotation, which is the one direction this check must never fail in.
    """
    assert C._number_forms(0.63) == ["0.63", "0.630", "0.6300"]
    assert C._occurs("0.63", "value was 0.63 here") is True
    assert C._occurs("0.63", "value was 0.6347 here") is False
    assert C._occurs("0.63", "value was 10.6300 here") is False


def test_trailing_zeros_still_match(corpus) -> None:
    """Widening was never the problem; shortening was. 6.5 must still find 6.50."""
    assert any(C._occurs(f, "rate 6.50 pct") for f in C._number_forms(6.5))


def test_absence_is_reported_as_absence_from_what_was_read(corpus) -> None:
    """"Not in the paper" is a claim this cannot support, and the caveat has to track what is
    actually read. Vector figures are read now; raster ones are not, so the sentence narrowed
    with the capability rather than staying at its original width.
    """
    out = C.verify(paper_id=PAPER, quoted_value=0.999, root=corpus)
    assert out["verdict"] == "not_in_extracted_text"
    assert "not a finding that the paper does not contain it" in out["why"]
    # The caveat tracks what is actually read, and every layer is now searched.
    assert "nothing" in out["not_searched"]


def test_the_caption_is_searchable_too(corpus) -> None:
    out = C.verify("per target success rates", paper_id=PAPER, root=corpus)
    assert out["overlap"] > 0.9


# ── vector figures: their own class, and their own verdict ──────────────────────────────

def test_a_figure_number_is_found_and_labelled_as_a_figure(corpus) -> None:
    """Across a random 50-image sample, 34% of figures print exact numbers — R-squared, MAE, and
    the sample sizes ttr.md makes mandatory. About half the figure files are vector PDFs whose
    text is typeset rather than pictured, so pdftotext reads them the way LaTeX prose is read.
    Measured over the corpus: 1,969 decimal figures appear in a vector figure and nowhere in the
    prose or tables, across 47 papers. Every one used to come back as not found.
    """
    out = C.verify(paper_id=PAPER, quoted_value=0.8626, root=corpus)
    assert out["verdict"] == "number_present_in_figure"
    assert out["evidence_layer"] == "figure_vector"
    assert out["figure"] == "figures/roc.pdf"


def test_a_figure_hit_is_not_reported_as_a_body_text_hit(corpus) -> None:
    """Its own class, as agreed with the client. Not a guess — the characters were typeset — but
    a number printed inside a plot is not the same statement as one written in a sentence, and
    the caller decides what that is worth.
    """
    out = C.verify(paper_id=PAPER, quoted_value=0.8626, root=corpus)
    assert out["verdict"] != "number_present"
    assert "not a guess" in out["note"]


def test_prose_wins_over_a_figure(corpus) -> None:
    """34.4 is in the Results text. A hit there must not be downgraded to a figure hit."""
    out = C.verify(paper_id=PAPER, quoted_value=34.4, root=corpus)
    assert out["verdict"] == "number_present"
    assert out["evidence_layer"] == "prose"


def test_a_table_hit_says_table(corpus) -> None:
    out = C.verify(paper_id=PAPER, quoted_value=0.063, root=corpus)
    assert out["verdict"] == "number_present"
    assert out["evidence_layer"] == "table"


def test_what_is_still_not_searched_is_named(corpus) -> None:
    """The caveat has to shrink as coverage grows, or it becomes a disclaimer nobody reads."""
    out = C.verify(paper_id=PAPER, quoted_value=0.999, root=corpus)
    assert out["verdict"] == "not_in_extracted_text"
    assert out["not_searched"].startswith("nothing")


# ── OCR: a reading, and named as one ────────────────────────────────────────────────────

def test_a_number_only_in_a_raster_figure_is_found(corpus) -> None:
    """19 papers have raster figures and no vector ones, so this is the only way to reach their
    figure numbers at all. Checked against three real figures whose contents were read by eye,
    the engine recovered 12 of 12 known values — including the cells of a data table rendered
    as an image.
    """
    out = C.verify(paper_id=PAPER, quoted_value=0.7412, root=corpus)
    assert out["verdict"] == "number_read_from_image"
    assert out["evidence_layer"] == "figure_ocr"
    assert out["engine"] == "macos-vision"
    assert out["ocr_confidence"] == 0.97


def test_the_verdict_is_named_for_the_act_not_the_outcome(corpus) -> None:
    """The same engine that recovered a data table also produced "00000.0000000000000". A
    misread number is indistinguishable in a response from a real one, so the verdict says the
    picture was read rather than that the number is present, and never says "present" alone.
    """
    out = C.verify(paper_id=PAPER, quoted_value=0.7412, root=corpus)
    assert out["verdict"] != "number_present"
    assert out["verdict"] != "number_present_in_figure"
    assert "not an extraction" in out["note"]


def test_ocr_ranks_below_every_other_layer(corpus) -> None:
    """Prose, tables and vector text are all searched first: a real body hit must never come
    back labelled as something an engine read off an image."""
    assert C.verify(paper_id=PAPER, quoted_value=34.4, root=corpus)["evidence_layer"] == "prose"
    assert C.verify(paper_id=PAPER, quoted_value=0.063, root=corpus)["evidence_layer"] == "table"
    assert (
        C.verify(paper_id=PAPER, quoted_value=0.8626, root=corpus)["evidence_layer"]
        == "figure_vector"
    )


def test_ocr_does_not_weaken_the_refusal(corpus) -> None:
    out = C.verify(paper_id=PAPER, quoted_value=0.999, root=corpus)
    assert out["verdict"] == "not_in_extracted_text"


# ── the excerpt, and the licence on it ──────────────────────────────────────────────────

def test_an_excerpt_is_returned_where_the_licence_allows_it(corpus) -> None:
    out = C.verify("machine learning protein structure", paper_id=PAPER, root=corpus)
    assert out["closest_text"]
    assert "excerpt_withheld" not in out


def test_an_excerpt_is_withheld_where_it_does_not(corpus, tmp_path) -> None:
    """A verdict is a statement about the paper and ours to give. 600 characters of a
    CC BY-NC-ND article sent over an API is the paper, in the part that matters. The location
    still comes back, which is what a reader needs in order to go and look.
    """
    restricted = [dict(c, redistributable="no", license="cc by-nc-nd") for c in CHUNKS]
    d = tmp_path / "chemist" / "text"
    d.mkdir(parents=True)
    other = "arxiv:9999.00001v1"
    for c in restricted:
        c["paper_id"] = other
    (d / f"{C.slug(other)}.jsonl").write_text(
        "\n".join(json.dumps(c) for c in restricted), encoding="utf-8"
    )
    out = C.verify("machine learning protein structure", paper_id=other, root=str(tmp_path))
    assert out["closest_chunk"] == "c-abstract"     # location still given
    assert out["closest_text"] is None              # text is not
    assert "does not permit redistribution" in out["excerpt_withheld"]


def test_an_unstated_licence_is_not_permission(corpus) -> None:
    """Opt-in. 169 of 316 entries are marked yes and all are CC BY; the rest are restricted or
    silent, and silence is not a permissive licence."""
    assert C._redistributable({"redistributable": "yes"}) is True
    assert C._redistributable({"redistributable": "unknown"}) is False
    assert C._redistributable({}) is False


# ── the passage itself ──────────────────────────────────────────────────────────────────

def test_a_passage_that_does_not_exist_is_reported(corpus) -> None:
    """The shape a fabricated reference takes once identifiers are required: the paper checks
    out, so nothing else gets looked at.
    """
    out = C.verify("a claim", passage_id=f"{PAPER}#c-nowhere", root=corpus)
    assert out["verdict"] == "passage_not_found"
    assert out["passage_exists"] is False


def test_text_we_do_not_hold_is_a_gap_not_a_failure(corpus) -> None:
    """147 of 316 entries are licensed so the text does not travel. Integration §〇 counts a
    declared gap as a valid output; a sentence written to cover it is not.
    """
    out = C.verify("a claim", paper_id="doi:10.9999/absent", root=corpus)
    assert out["verdict"] == "unverifiable"
    assert out["text_available"] is False
    assert "not in this deployment" in out["gap"]


def test_no_corpus_configured_is_also_unverifiable(monkeypatch) -> None:
    monkeypatch.delenv("LOKA_PAPERS", raising=False)
    assert C.load_chunks(PAPER) is None
    assert C.verify("a claim", paper_id=PAPER)["verdict"] == "unverifiable"


# ── the claim: reported, never adjudicated ──────────────────────────────────────────────

def test_claim_overlap_is_reported_and_is_not_a_verdict(corpus) -> None:
    """The honest limit. A fair paraphrase can share few words, and a claim can share most of
    its words with a passage that says the opposite — so a proportion is evidence for a reader,
    and calling it "grounded" would certify what this code cannot see.
    """
    out = C.verify(
        "machine learning provides solutions for protein structure problems",
        paper_id=PAPER, root=corpus,
    )
    assert out["verdict"] == "overlap_reported"
    assert out["overlap"] > 0.5
    assert out["closest_chunk"] == "c-abstract"
    assert "Not a finding that the passage supports the claim" in out["note"]


def test_the_words_that_are_absent_are_named(corpus) -> None:
    """A proportion alone cannot be acted on; the missing words can."""
    out = C.verify("quantum entanglement in ribosome assembly", paper_id=PAPER, root=corpus)
    assert out["overlap"] < 0.5
    assert "quantum" in out["absent_words"]


# ── the batch ───────────────────────────────────────────────────────────────────────────

def test_a_batch_separates_refuted_from_unverifiable(corpus) -> None:
    """"We do not hold the text" is not a finding about the citation, and folding it in with a
    refutation would make a licence gap read as a fabrication.
    """
    out = C.verify_many(
        [
            {"paper_id": PAPER, "quoted_value": 34.4},          # present
            {"paper_id": PAPER, "quoted_value": 99.7},          # refuted
            {"paper_id": PAPER, "passage_id": f"{PAPER}#c-x"},  # refuted
            {"paper_id": "doi:10.9999/absent"},                 # unverifiable
        ],
        root=corpus,
    )
    assert out["n"] == 4
    assert out["n_not_found"] == 2
    assert out["n_unverifiable"] == 1
    assert out["verdicts"]["number_present"] == 1


def test_the_endpoint_serves_it() -> None:
    from fastapi.testclient import TestClient
    from loka_api.app import create_app

    client = TestClient(create_app())
    r = client.post("/scientist/verify-citation", json={
        "items": [{"paper_id": "doi:10.9999/absent", "quoted_value": 1.0}],
    })
    assert r.status_code == 200, r.text
    assert r.json()["n"] == 1
