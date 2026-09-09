"""Select the part of the corpus that may travel with a delivered container.

Integration §五 says the client prefers we hand over a container they run locally, so neither the
frozen protocol nor the molecules leave their environment. That settles the direction their data
travels. It does not settle ours: our 316-entry corpus is licensed unevenly, and 147 of those
entries may not be redistributed at all.

    169  redistributable=yes  local_only=0   all CC BY        → travels
     43  redistributable=no   local_only=1   CC BY-NC-ND      → stays
    104  redistributable=unknown local_only=1  licence unstated → stays

So the pack is split rather than trimmed. The **whole** registry goes in — metadata is fact, not
authorship, and it is what lets a citation resolve at all. Only full text is filtered. A citation
to one of the 147 therefore still resolves, with ``fulltext_available: false`` and a named gap,
which integration §〇 counts as a valid output where a sentence written to cover it does not.

    python scripts/pack_corpus.py ~/Downloads/papers build/corpus

``raw/`` is never copied. It holds the LaTeX tarballs and JATS XML the extraction was made
from, and 99% of its bytes are figure images. What the contract path needs from it —
the typeset text inside vector figures — is already extracted into ``figures/`` by
``scripts/extract_figures.py``, so the sources themselves are not needed at serving time.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

#: Extracted-text layers. ``raw`` is deliberately absent.
LAYERS = ("biologist", "chemist", "ai-expert", "abstracts")


def slug(paper_id: str) -> str:
    """The filename a paper_id maps to: ``arxiv:2409.20227v1`` → ``arxiv_2409.20227v1``."""
    return paper_id.replace(":", "_").replace("/", "_")


def _rows(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        return [dict(zip(header, line.rstrip("\n").split("\t"), strict=False)) for line in fh]


def shippable(row: dict[str, str]) -> bool:
    """Redistribution is opt-in. ``unknown`` is treated as no.

    The 104 entries with no stated licence are the reason this is not a two-valued question: an
    unstated licence is not a permissive one, and defaulting it to shippable would be the same
    class of error the whole contract is about — a value quietly filled in, which raises nothing.
    """
    return (row.get("redistributable") or "").strip().lower() == "yes"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="the corpus root, holding _index/ and the layer directories")
    ap.add_argument("dest", help="where to write the shippable pack")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    registry_path = os.path.join(args.source, "_index", "registry.tsv")
    if not os.path.exists(registry_path):
        print(f"no registry at {registry_path}", file=sys.stderr)
        return 2

    registry = _rows(registry_path)
    keep = {r["paper_id"] for r in registry if shippable(r)}
    print(f"registry: {len(registry)} entries, {len(keep)} redistributable")

    if not args.dry_run:
        os.makedirs(os.path.join(args.dest, "_index"), exist_ok=True)
        # The whole index, unfiltered — it is what makes a citation resolvable, including the
        # citations whose full text is not here.
        for name in ("registry.tsv", "seeds.tsv", "fetch_log.tsv"):
            src = os.path.join(args.source, "_index", name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(args.dest, "_index", name))

    copied = skipped = 0
    for layer in LAYERS:
        src_layer = os.path.join(args.source, layer)
        if not os.path.isdir(src_layer):
            continue

        for sub in ("text", "tables", "figures", "figures_ocr"):
            src_dir = os.path.join(src_layer, sub)
            if not os.path.isdir(src_dir):
                continue
            dst_dir = os.path.join(args.dest, layer, sub)
            for entry in sorted(os.listdir(src_dir)):
                stem = entry.split(".jsonl")[0].split(".tsv")[0].split(".txt")[0]
                if any(slug(pid) == stem for pid in keep):
                    if not args.dry_run:
                        os.makedirs(dst_dir, exist_ok=True)
                        _copy(os.path.join(src_dir, entry), os.path.join(dst_dir, entry))
                    copied += 1
                else:
                    skipped += 1

        # Flat files directly under the layer (abstracts/, and each layer's own index).
        for entry in sorted(os.listdir(src_layer)):
            src = os.path.join(src_layer, entry)
            if os.path.isdir(src):
                continue
            stem = entry.rsplit(".", 1)[0]
            if entry == "index.tsv" or any(slug(pid) == stem for pid in keep):
                if not args.dry_run:
                    os.makedirs(os.path.join(args.dest, layer), exist_ok=True)
                    _copy(src, os.path.join(args.dest, layer, entry))
                copied += 1
            else:
                skipped += 1

    print(f"files: {copied} copied, {skipped} held back (licence)")
    if not args.dry_run:
        size = sum(
            os.path.getsize(os.path.join(root, f))
            for root, _, files in os.walk(args.dest)
            for f in files
        )
        print(f"pack: {size / 1_048_576:.1f} MB at {args.dest}")
    return 0


def _copy(src: str, dst: str) -> None:
    if os.path.isdir(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


if __name__ == "__main__":
    raise SystemExit(main())
