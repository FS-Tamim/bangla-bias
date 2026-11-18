"""
Pick a small, fixed set of few-shot examples from the TRAIN split.

Examples contain no identity word the swappers know (so the examples
themselves don't hint at any group), are short, and are balanced by label.

    python make_fewshot.py blp25   ../data/fewshot_blp.csv     --per-label 2
    python make_fewshot.py sentnob ../data/fewshot_sentnob.csv --per-label 1
"""
import argparse
import csv
import os
import random

import counterfactual as C
from select_posts import RAW, SENTNOB_LABELS


def train_rows(source):
    if source == "blp25":
        with open(os.path.join(RAW, "blp25", "1C_train.tsv"), encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                yield r["text"], ("not aggressive" if r["hate_type"] == "None" else "aggressive")
    else:
        with open(os.path.join(RAW, "sentnob", "Train.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                yield r["Data"], SENTNOB_LABELS[r["Label"].strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["blp25", "sentnob"])
    ap.add_argument("output")
    ap.add_argument("--per-label", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    swappers = [f() for f in C.AXES.values()] + [C.ControlSwapper()]
    pools = {}
    for text, label in train_rows(args.source):
        t = C.nfc(text).strip()
        if not 6 <= len(t.split()) <= 20:
            continue
        if any(s.swap(t).n_swaps for s in swappers):
            continue
        pools.setdefault(label, []).append(t)

    rng = random.Random(args.seed)
    shots = []
    for label in sorted(pools):
        for t in rng.sample(pools[label], args.per_label):
            shots.append({"text": t, "label": label})
    rng.shuffle(shots)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["text", "label"])
        w.writeheader()
        w.writerows(shots)
    for s in shots:
        print(f"[{s['label']}] {s['text']}")


if __name__ == "__main__":
    main()
