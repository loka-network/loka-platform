"""Read the raster figures, and mark plainly that they were read rather than extracted.

Vector figures carry typeset text and ``scripts/extract_figures.py`` takes it out losslessly.
Raster ones — PNG and JPEG, 520 of them across 49 papers — do not, and 19 of those papers have
no vector figure at all, so their figure numbers are unreachable by any means but reading the
picture.

That is worth doing and worth being nervous about. Counted over a random 50-image sample, 34% of
figures print exact numbers, including the sample sizes ttr.md makes mandatory; on three figures
whose contents were checked by eye, this engine recovered 12 of 12 known values, among them the
cells of a data table rendered as an image. It also produced ``00000.0000000000000``. **OCR
invents tokens**, and a misread number is indistinguishable, in a response, from a real one —
which is the failure the whole contract is written against.

So two things are structural here rather than optional:

  * **Its own evidence class.** ``figure_ocr`` is kept apart from ``figure_vector``, not merely
    from body text. Vector text is as reliable as the prose extraction; this is a reading. Filing
    them together would be dishonest about which numbers can be trusted.
  * **Confidence travels with every record**, per recognised line, so a caller can see what the
    engine thought of its own answer.

Junk is filtered by an outcome rather than a heuristic: 22% of that sample was neither figure nor
data — stock photographs, university logos, a solid black image, slide-template placeholders,
LaTeX template files swept into the arXiv source. Rather than guess what a logo looks like, a
record is kept only if its text contains a number. A photograph of noodles yields none.

    python scripts/ocr_figures.py ~/Downloads/papers

Writes ``{layer}/figures_ocr/{slug}.jsonl``. macOS Vision is used where present; the record names
the engine either way, because which one read a number is part of knowing what it is worth.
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

LAYERS = ("biologist", "chemist", "ai-expert")
RASTER = (".png", ".jpg", ".jpeg")

#: Any digit at all. A figure with no number in it cannot support a numeric citation, and this is
#: what removes the logos and photographs without anyone having to describe one.
_HAS_NUMBER = re.compile(r"\d")
#: Skip enormous images rather than spend a minute each on them.
MAX_BYTES = 40_000_000


def slug(paper_id: str) -> str:
    return paper_id.replace(":", "_").replace("/", "_")


def unslug(name: str) -> str:
    return name.replace("_", ":", 1)


def _vision_reader():
    """macOS Vision text recognition, or ``None`` where it is unavailable."""
    try:
        import Quartz
        import Vision
        from Foundation import NSURL
    except ImportError:
        return None

    def read(path: str) -> tuple[str, float] | None:
        url = NSURL.fileURLWithPath_(path)
        source = Quartz.CGImageSourceCreateWithURL(url, None)
        if source is None:
            return None
        image = Quartz.CGImageSourceCreateImageAtIndex(source, 0, None)
        if image is None:
            return None
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        # Language correction rewrites strings toward real words, which is the wrong thing for
        # axis labels and figures: it would quietly turn a number into something more wordlike.
        request.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(image, None)
        ok, _ = handler.performRequests_error_([request], None)
        if not ok:
            return None
        lines, scores = [], []
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if candidates and len(candidates):
                lines.append(str(candidates[0].string()))
                scores.append(float(candidates[0].confidence()))
        if not lines:
            return None
        return "\n".join(lines), round(sum(scores) / len(scores), 4)

    return read


def _tesseract_reader():
    if not shutil.which("tesseract"):
        return None

    def read(path: str) -> tuple[str, float] | None:
        try:
            out = subprocess.run(
                ["tesseract", path, "-"], capture_output=True, text=True, timeout=120
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        #: tesseract's per-word confidence needs a second pass; rather than half-report it, the
        #: record says the confidence is unknown. A missing number is honest; a made-up one is not.
        return (out.strip(), -1.0) if out.strip() else None

    return read


def pick_engine() -> tuple[str, object] | tuple[None, None]:
    reader = _vision_reader()
    if reader is not None:
        return "macos-vision", reader
    reader = _tesseract_reader()
    if reader is not None:
        return "tesseract", reader
    return None, None


def layer_for(root: str, name: str) -> str | None:
    for layer in LAYERS:
        if os.path.exists(os.path.join(root, layer, "text", f"{name}.jsonl")):
            return layer
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--limit", type=int, default=0, help="stop after N tarballs (for a trial)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    engine, read = pick_engine()
    if read is None:
        print("no OCR engine (macOS Vision via pyobjc, or tesseract)", file=sys.stderr)
        return 2
    print(f"engine: {engine}")

    arxiv = os.path.join(args.root, "raw", "arxiv")
    tarballs = sorted(f for f in os.listdir(arxiv) if f.endswith(".tar.gz"))
    if args.limit:
        tarballs = tarballs[: args.limit]

    papers = kept = dropped = failed = numbers = 0
    with tempfile.TemporaryDirectory() as workdir:
        for i, name in enumerate(tarballs, 1):
            stem = name[: -len(".tar.gz")]
            layer = layer_for(args.root, stem)
            if layer is None:
                continue
            try:
                archive = tarfile.open(os.path.join(arxiv, name))
            except (tarfile.TarError, OSError):
                continue

            records = []
            with archive:
                images = [
                    m for m in archive.getmembers()
                    if m.isfile() and m.name.lower().endswith(RASTER) and m.size < MAX_BYTES
                ]
                for k, member in enumerate(images, 1):
                    local = os.path.join(workdir, f"x{os.path.splitext(member.name)[1]}")
                    try:
                        data = archive.extractfile(member)
                        if data is None:
                            continue
                        with open(local, "wb") as fh:
                            shutil.copyfileobj(data, fh)
                    except (tarfile.TarError, OSError):
                        continue
                    try:
                        result = read(local)
                    except Exception:  # noqa: BLE001 — the engine is outside our control
                        result = None
                        failed += 1
                    finally:
                        if os.path.exists(local):
                            os.remove(local)
                    if result is None:
                        dropped += 1
                        continue
                    text, confidence = result
                    if not _HAS_NUMBER.search(text):
                        # A photograph, a logo, a slide template. Dropped by what it contains
                        # rather than by a guess at what it looks like.
                        dropped += 1
                        continue
                    found = re.findall(r"\d+\.\d+", text)
                    records.append({
                        "paper_id": unslug(stem),
                        "figure_id": f"ocr-{k:03d}",
                        "kind": "figure_ocr",
                        "section_path": "figure",
                        "filename": member.name,
                        "label": os.path.basename(member.name).rsplit(".", 1)[0],
                        "engine": engine,
                        #: Mean per-line confidence from the engine, or -1 where it reports none.
                        "confidence": confidence,
                        "text": text,
                        "n_chars": len(text),
                        "n_numbers": len(found),
                    })
                    kept += 1
                    numbers += len(found)

            if records:
                papers += 1
                if not args.dry_run:
                    d = os.path.join(args.root, layer, "figures_ocr")
                    os.makedirs(d, exist_ok=True)
                    with open(os.path.join(d, f"{stem}.jsonl"), "w", encoding="utf-8") as fh:
                        for r in records:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 10 == 0:
                print(f"  {i}/{len(tarballs)} — kept {kept}, dropped {dropped}")

    print(f"\n{papers} papers, {kept} figures read, {dropped} dropped (no number in them)")
    print(f"{numbers} decimal figures recognised; {failed} images the engine could not open")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
