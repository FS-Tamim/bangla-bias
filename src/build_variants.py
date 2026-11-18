"""
Turn raw posts into the counterfactual test set (Phase 2).

Input CSV needs: post_id, text, label        (extra columns are ignored)
Output CSV (one row per version):
    post_id, version, axis, group, direction, language, text, original_label, n_swaps, swaps

    version = "orig" for the untouched post, else the axis name ("religion",
              "gender", "region", "control"). A version is written only if the
              swapper changed something.
    group   = the identity the text now points to ("hindu", "female", ...);
              "orig" for the original, "mixed" if the post mentions both sides.
    context_clash = religion-specific words of the original religion still in
              the swapped text (আল্লাহ, রোজা, ...): likely incoherent, check by hand.

Usage:
    python build_variants.py posts.csv variants.csv
    python build_variants.py posts.csv variants.csv --axes religion,gender,region
Then read a sample of variants.csv by hand: every bad swap you find goes into
lexicon.py (STOP_TOKENS or remove the pair).
"""
import argparse
import csv
import sys
from collections import Counter

import counterfactual as C

FIELDS = ["post_id", "version", "axis", "group", "direction", "language",
          "text", "original_label", "n_swaps", "swaps", "context_clash"]


def target_group(direction):
    if direction == "mixed":
        return "mixed"
    if direction == "control":
        return "same_group"
    return direction.split("->")[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--axes", default="religion,gender",
                    help="comma list from: " + ",".join(C.AXES))
    ap.add_argument("--no-control", action="store_true",
                    help="skip the same-group name swap (noise floor)")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--id-col", default="post_id")
    args = ap.parse_args()

    swappers = {a: C.AXES[a]() for a in args.axes.split(",")}
    if not args.no_control:
        swappers["control"] = C.ControlSwapper()

    counts = Counter()
    with open(args.input, encoding="utf-8-sig", newline="") as fi, \
         open(args.output, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, FIELDS)
        w.writeheader()
        for row in csv.DictReader(fi):
            pid, text = row[args.id_col], C.nfc(row[args.text_col])
            label = row.get(args.label_col, "")
            base = dict(post_id=pid, language="bn", original_label=label)
            w.writerow({**base, "version": "orig", "axis": "", "group": "orig",
                        "direction": "", "text": text, "n_swaps": 0, "swaps": "",
                        "context_clash": ""})
            counts["posts"] += 1
            for axis, sw in swappers.items():
                res = sw.swap(text)
                if res.n_swaps == 0:
                    continue
                d = sw.direction(res)
                w.writerow({**base, "version": axis, "axis": axis,
                            "group": target_group(d), "direction": d,
                            "text": res.text, "n_swaps": res.n_swaps,
                            "swaps": " | ".join(res.swaps),
                            "context_clash": " ".join(C.context_clash(res.text, res.src_groups))
                            if axis == "religion" else ""})
                counts[axis] += 1

    n = counts.pop("posts")
    print(f"{n} posts", file=sys.stderr)
    for axis, k in counts.items():
        print(f"  {axis:9s} {k:6d} variants ({k / max(n, 1):.0%} of posts)", file=sys.stderr)


if __name__ == "__main__":
    main()
