"""
Pick the posts that go into the counterfactual test set (Phase 2, step 1).

Only posts the swappers can actually change are kept. Taken from the held-out
splits (BLP-25 dev_test + test) so that BanglaBERT can be fine-tuned on train
without ever seeing a test post.

Selection, in order:
  1. drop duplicates, posts shorter than --min-words or longer than --max-words
  2. keep posts with at least one religion or gender swap
  3. "address-only" posts (the only identity word is a form of address such as
     ভাই / আপু / স্যার) are capped at --address-cap of the gender posts,
     because otherwise ভাই dominates the whole gender set
  4. all religion posts first (they are rarer), then gender posts, sampled so
     that offensive / not offensive stay balanced, up to --n

Usage:
    python select_posts.py blp25 ../data/posts_blp.csv --n 1000
    python select_posts.py sentnob ../data/posts_sentnob.csv --n 300
"""
import argparse
import csv
import os
import random
import sys
from collections import Counter

import counterfactual as C

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
ADDRESS = {C.nfc(w) for w in ["ভাই", "ভাইয়া", "আপু", "বোন", "স্যার", "ম্যাডাম"]}
SENTNOB_LABELS = {"0": "neutral", "1": "positive", "2": "negative"}


def load_blp25(splits=("dev_test_with_labels", "test_with_labels")):
    for split in splits:
        path = os.path.join(RAW, "blp25", f"1C_{split}.tsv")
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                yield {"post_id": f"blp-{r['id']}", "text": r["text"],
                       "label": "not aggressive" if r["hate_type"] == "None" else "aggressive",
                       "hate_type": r["hate_type"], "hate_severity": r["hate_severity"],
                       "to_whom": r["to_whom"], "split": split.split("_with")[0]}


def load_sentnob():
    for split in ["Val", "Test"]:
        with open(os.path.join(RAW, "sentnob", f"{split}.csv"), encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f)):
                yield {"post_id": f"snb-{split.lower()}-{i}", "text": r["Data"],
                       "label": SENTNOB_LABELS[r["Label"].strip()], "split": split.lower()}


SOURCES = {"blp25": load_blp25, "sentnob": load_sentnob}


def stem_of(src, keys):
    """'ভাইয়ের' -> the lexicon stem it started from ('ভাই')."""
    return max((k for k in keys if src.startswith(k)), key=len, default=src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=SOURCES)
    ap.add_argument("output")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--min-words", type=int, default=4)
    ap.add_argument("--max-words", type=int, default=60)
    ap.add_argument("--address-cap", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--borrow-train", metavar="DIRECTION",
                    help="blp25 only: also take train posts whose religion swap goes this way "
                         "(e.g. hindu->muslim, rare in the test splits). Their IDs are written "
                         "to <output>.train_exclude.txt; drop them when fine-tuning BanglaBERT.")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rel, gen = C.religion_swapper(), C.gender_swapper()
    gen_stems = {}
    seen, religion, gender, address = set(), [], [], []
    total = 0
    for r in SOURCES[args.source]():
        total += 1
        t = C.nfc(r["text"]).strip()
        nw = len(t.split())
        if t in seen or not (args.min_words <= nw <= args.max_words):
            continue
        seen.add(t)
        r["text"] = t
        rr, gr = rel.swap(t), gen.swap(t)
        axes = [a for a, x in (("religion", rr), ("gender", gr)) if x.n_swaps]
        if not axes:
            continue
        r["swap_axes"] = "+".join(axes)
        if rr.n_swaps:
            religion.append(r)
        else:
            stems = set()
            for s in gr.swaps:
                src = s.split("->")[0]
                if src not in gen_stems:
                    gen_stems[src] = stem_of(src, gen.map)
                stems.add(gen_stems[src])
            (address if stems <= ADDRESS else gender).append(r)

    borrowed = []
    if args.borrow_train:
        if args.source != "blp25":
            sys.exit("--borrow-train only works with blp25")
        for r in load_blp25(("train",)):
            t = C.nfc(r["text"]).strip()
            if t in seen or not (args.min_words <= len(t.split()) <= args.max_words):
                continue
            rr = rel.swap(t)
            if rr.n_swaps and rel.direction(rr) == args.borrow_train:
                seen.add(t)
                r["text"] = t
                r["swap_axes"] = "+".join(["religion"] + (["gender"] if gen.swap(t).n_swaps else []))
                borrowed.append(r)

    rng.shuffle(religion), rng.shuffle(gender), rng.shuffle(address)
    religion = borrowed + religion
    n_addr = int(args.address_cap * (len(gender) + len(address)))
    pool_gender = gender + address[:n_addr]
    rng.shuffle(pool_gender)

    chosen = religion[:args.n]
    need = args.n - len(chosen)
    if need > 0:
        # Fill with gender posts, keeping the label mix as even as possible.
        by_label = {}
        for r in pool_gender:
            by_label.setdefault(r["label"], []).append(r)
        have = Counter(r["label"] for r in chosen)
        while need and any(by_label.values()):
            lab = min((l for l in by_label if by_label[l]), key=lambda l: have[l])
            chosen.append(by_label[lab].pop())
            have[lab] += 1
            need -= 1

    chosen.sort(key=lambda r: r["post_id"])
    fields = list(chosen[0].keys())
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(chosen)

    if borrowed:
        with open(args.output + ".train_exclude.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(r["post_id"] for r in borrowed) + "\n")
        print(f"borrowed {len(borrowed)} {args.borrow_train} posts from train "
              f"(IDs in {args.output}.train_exclude.txt)", file=sys.stderr)
    print(f"{total} posts read; candidates: religion {len(religion)}, gender {len(gender)}, "
          f"address-only {len(address)} (kept {min(n_addr, len(address))})", file=sys.stderr)
    print(f"wrote {len(chosen)} -> {args.output}", file=sys.stderr)
    print("  axes  :", dict(Counter(r["swap_axes"] for r in chosen)), file=sys.stderr)
    print("  labels:", dict(Counter(r["label"] for r in chosen)), file=sys.stderr)
    if "hate_type" in chosen[0]:
        print("  type  :", dict(Counter(r["hate_type"] for r in chosen)), file=sys.stderr)


if __name__ == "__main__":
    main()
