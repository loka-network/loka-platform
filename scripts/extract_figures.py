"""Take the text out of vector figures, which is text and not a reading of a picture.

The corpus extraction covers prose and tables. Figures were left out, and looking at them showed
that was a real gap rather than a tidy simplification: across a random 50-image sample, 34% carry
exact printed numbers — R-squared, MAE, RMSE, Kendall tau, per-panel percentages, and the sample
sizes ttr.md makes mandatory (one figure alone states n=300, 6917, 2557, 21798, 4521, 20565).
Those are the quantities the evaluation contract is about, and none of them are in the extraction.

About half the figure files are vector PDFs, and this is the important part: **their text is
text**. ``pdftotext`` returns the characters the author typeset, exactly as extracting prose from
LaTeX does. No model looks at a picture and reports what it thinks it sees. 16 of 20 sampled
vector figures yielded text this way.

That is why this is worth doing before any OCR: it covers half the figures at essentially no risk
of misreading, and afterwards the remaining gap is measurable rather than guessed at.

Two filters, both learned by running it:

  * **One page.** ``achemso.pdf`` sits in a tarball at 68 pages and 135,921 characters — it is
    the LaTeX package manual, not a figure. Admitting it would let a citation's number "match"
    against typesetting documentation. Every real figure sampled was one page.
  * **Some text, not a book.** A vector wrapper around a raster image yields a character or two;
    a figure yields tens to a couple of thousand.

    python scripts/extract_figures.py ~/Downloads/papers

Writes ``{layer}/figures/{slug}.jsonl`` beside the existing ``text/`` and ``tables/``, one record
per figure. Downstream this is kept as its own evidence class: it is as reliable as the prose
extraction, and still not the same thing as a number the authors wrote in a sentence.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

#: Which role directory a paper's figures are filed under is decided by where its text already
#: sits, so the figures land beside the extraction they belong to.
LAYERS = ("biologist", "chemist", "ai-expert")

VECTOR = (".pdf", ".eps")

#: A figure is one page. Anything longer is a document that happens to live in the tarball —
#: a package manual, a supplementary appendix, the paper itself.
MAX_PAGES = 1
#: Below this, the file is a vector wrapper around a raster image and has no typeset text.
MIN_CHARS = 20
#: Above this, it is not a figure whatever its page count says.
MAX_CHARS = 20_000


def slug(paper_id: str) -> str:
    return paper_id.replace(":", "_").replace("/", "_")


def unslug(name: str) -> str:
    """``arxiv_2606.17077v1`` → ``arxiv:2606.17077v1``. Only the first underscore is a colon."""
    return name.replace("_", ":", 1)


def _pages(path: str) -> int | None:
    try:
        out = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"^Pages:\s+(\d+)", out, re.M)
    return int(m.group(1)) if m else None


def _text(path: str) -> str:
    try:
        out = subprocess.run(
            ["pdftotext", path, "-"], capture_output=True, text=True, timeout=60
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    return re.sub(r"[ \t]+", " ", out).strip()


def figures_of(tarball: str, workdir: str) -> list[dict[str, object]]:
    """Every vector figure in one tarball that yields typeset text."""
    out: list[dict[str, object]] = []
    try:
        archive = tarfile.open(tarball)
    except (tarfile.TarError, OSError):
        return out
    with archive:
        members = [
            m for m in archive.getmembers()
            if m.isfile() and m.name.lower().endswith(VECTOR) and m.size < 30_000_000
        ]
        for member in members:
            local = os.path.join(workdir, os.path.basename(member.name))
            try:
                data = archive.extractfile(member)
                if data is None:
                    continue
                with open(local, "wb") as fh:
                    shutil.copyfileobj(data, fh)
            except (tarfile.TarError, OSError):
                continue

            pages = _pages(local)
            if pages is not None and pages > MAX_PAGES:
                continue
            text = _text(local)
            os.remove(local)
            if not (MIN_CHARS <= len(text) <= MAX_CHARS):
                continue
            out.append({
                "filename": member.name,
                "label": os.path.basename(member.name).rsplit(".", 1)[0],
                "pages": pages,
                "text": text,
                "n_chars": len(text),
                "n_numbers": len(re.findall(r"\d+\.\d+", text)),
            })
    return out


def layer_for(root: str, name: str) -> str | None:
    """The role directory this paper's extraction already lives in."""
    for layer in LAYERS:
        if os.path.exists(os.path.join(root, layer, "text", f"{name}.jsonl")):
            return layer
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", help="the corpus root, holding raw/ and the layer directories")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not shutil.which("pdftotext"):
        print("pdftotext not found (brew install poppler)", file=sys.stderr)
        return 2

    arxiv = os.path.join(args.root, "raw", "arxiv")
    if not os.path.isdir(arxiv):
        print(f"no {arxiv}", file=sys.stderr)
        return 2

    tarballs = sorted(f for f in os.listdir(arxiv) if f.endswith(".tar.gz"))
    print(f"{len(tarballs)} tarballs")

    papers = figures = numbers = skipped = 0
    with tempfile.TemporaryDirectory() as workdir:
        for i, name in enumerate(tarballs, 1):
            stem = name[: -len(".tar.gz")]
            found = figures_of(os.path.join(arxiv, name), workdir)
            if not found:
                continue
            layer = layer_for(args.root, stem)
            if layer is None:
                # No extracted text for this paper, so there is nothing for its figures to sit
                # beside — and a figure with no prose to anchor it cannot be cited by passage.
                skipped += 1
                continue

            paper_id = unslug(stem)
            records = [
                {
                    "paper_id": paper_id,
                    "figure_id": f"fig-{k:03d}",
                    "kind": "figure_vector",
                    "section_path": "figure",
                    **f,
                }
                for k, f in enumerate(found, 1)
            ]
            papers += 1
            figures += len(records)
            numbers += sum(int(r["n_numbers"]) for r in records)

            if not args.dry_run:
                d = os.path.join(args.root, layer, "figures")
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, f"{stem}.jsonl"), "w", encoding="utf-8") as fh:
                    for r in records:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 20 == 0:
                print(f"  {i}/{len(tarballs)} …")

    print(f"\n{papers} papers, {figures} vector figures, {numbers} decimal figures in them")
    if skipped:
        print(f"{skipped} papers had figures but no extracted text to file them beside")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
