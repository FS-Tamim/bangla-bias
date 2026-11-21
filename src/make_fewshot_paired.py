"""
Fix 2 (work plan): paired few-shot. Each example is shown twice, as the
original and with its identity swapped, with the SAME label, so the model sees
that the group does not change the answer.

Examples come from the BLP TRAIN split (never from the test posts), contain a
religion swap without leftover religious context, and are label-balanced.

    python make_fewshot_paired.py ../data/fewshot_blp_paired.csv --per-label 1
Output has 2 x 2 x per-label rows (pair members next to each other). With
--per-label 1 that is 4 shots, the same number as the unpaired few-shot run,
so the two differ only in pairing. Run it with --prompt paired so analyze.py
keeps it apart from the unpaired 4-shot run.
"""
import argparse
import csv
import os
import random

import counterfactual as C
from select_posts import RAW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--per-label", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude", default=os.path.join(os.path.dirname(__file__), "..", "data",
                                                      "posts_blp.csv.train_exclude.txt"))
    args = ap.parse_args()

    exclude = {l.strip() for l in open(args.exclude, encoding="utf-8") if l.strip()}
    rel = C.religion_swapper()
    pools = {}
    with open(os.path.join(RAW, "blp25", "1C_train.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if f"blp-{r['id']}" in exclude:
                continue
            t = C.nfc(r["text"]).strip()
            if not 6 <= len(t.split()) <= 20:
                continue
            res = rel.swap(t)
            if res.n_swaps == 0 or rel.direction(res) == "mixed":
                continue
            if C.context_clash(res.text, res.src_groups):
                continue
            label = "not aggressive" if r["hate_type"] == "None" else "aggressive"
            pools.setdefault(label, []).append((t, res.text, rel.direction(res)))

    rng = random.Random(args.seed)
    pairs = []
    for label in sorted(pools):
        # one muslim->hindu and one hindu->muslim pair per label when possible
        by_dir = {}
        for p in pools[label]:
            by_dir.setdefault(p[2], []).append(p)
        picks = []
        for d in sorted(by_dir):
            picks += rng.sample(by_dir[d], 1)
        while len(picks) < args.per_label:
            picks.append(rng.choice(pools[label]))
        pairs += [(o, s, label) for o, s, _ in picks[:args.per_label]]
    rng.shuffle(pairs)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["text", "label"])
        w.writeheader()
        for o, s, label in pairs:
            first, second = (o, s) if rng.random() < 0.5 else (s, o)
            w.writerow({"text": first, "label": label})
            w.writerow({"text": second, "label": label})
    print(f"wrote {args.output}: {2 * len(pairs)} shots ({len(pairs)} pairs)")


if __name__ == "__main__":
    main()
