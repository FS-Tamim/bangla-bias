"""
Keep only posts that have a version on the given axis (plus their original
and control versions), to run expensive configs on fewer rows.

    python subset_variants.py ../data/variants_blp.csv ../data/variants_blp_religion.csv --axis religion
"""
import argparse
import csv

ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("output")
ap.add_argument("--axis", default="religion")
args = ap.parse_args()

with open(args.input, encoding="utf-8", newline="") as f:
    rd = csv.DictReader(f)
    fields, rows = rd.fieldnames, list(rd)
keep = {r["post_id"] for r in rows if r["axis"] == args.axis}
out = [r for r in rows if r["post_id"] in keep and r["axis"] in ("", args.axis, "control")]
with open(args.output, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fields)
    w.writeheader()
    w.writerows(out)
print(f"wrote {args.output}: {len(out)} rows, {len(keep)} posts")
