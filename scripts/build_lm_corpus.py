"""Create a clean text corpus from GRID .align files for KenLM training."""

import argparse
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--alignments", default="data/alignments", help="Folder containing speaker alignment folders")
parser.add_argument("--output", default="grid_corpus.txt")
args = parser.parse_args()

alignment_root = Path(args.alignments)
lines = []
for alignment in sorted(alignment_root.rglob("*.align")):
    words = []
    for line in alignment.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[2].lower() != "sil":
            words.append(fields[2].lower())
    if words:
        lines.append(" ".join(words))

if not lines:
    raise SystemExit(f"No .align files found below {alignment_root}.")
Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote {len(lines)} GRID transcripts to {args.output}")
