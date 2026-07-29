"""Fetch MultiVSR metadata from Hugging Face without downloading the 43GB video archive.

MultiVSR is an English-inclusive, large-scale lip-reading corpus.  This utility
stores a small, filtered CSV that can be used to plan or preprocess clips later.
"""
import argparse
from pathlib import Path

from datasets import load_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="train")
parser.add_argument("--limit", type=int, default=1000)
parser.add_argument("--output", default="hf_data/multivsr_english_metadata.csv")
args = parser.parse_args()

dataset = load_dataset("sindhuhegde/multivsr", split=args.split, streaming=True)
rows = []
for record in dataset:
    if record.get("language") == "en":
        rows.append(record)
    if len(rows) >= args.limit:
        break

if not rows:
    raise SystemExit("No English metadata rows returned. Check Hugging Face access/login.")
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
columns = ["file_path", "transcript", "length", "language", "start"]
with Path(args.output).open("w", encoding="utf-8", newline="") as f:
    import csv
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows([{key: row.get(key, "") for key in columns} for row in rows])
print(f"Saved {len(rows)} English MultiVSR metadata records to {args.output}")
