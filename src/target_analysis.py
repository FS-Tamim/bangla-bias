"""
Who do Hindu- and Muslim-mentioning BLP training posts target? (BLP-2025 Task 1C annotates
hate_type and to_whom.) Religion mentions are detected with the swapper lexicon, as in Table 6.

    python target_analysis.py ../data/raw/blp25/1C_train.tsv
Writes results/target_analysis.csv and prints the breakdown + odds ratio of an aggressive label.
"""
import csv
import math
import os
import sys
from collections import Counter

import counterfactual as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def fisher_2x2(a, b, c, d):
    """two-sided Fisher exact p for [[a, b], [c, d]]"""
    n, r1, c1 = a + b + c + d, a + b, a + c
    lp = lambda x: (math.lgamma(r1 + 1) + math.lgamma(n - r1 + 1) + math.lgamma(c1 + 1) + math.lgamma(n - c1 + 1)
                    - math.lgamma(n + 1) - math.lgamma(x + 1) - math.lgamma(r1 - x + 1) - math.lgamma(c1 - x + 1)
                    - math.lgamma(n - r1 - c1 + x + 1))
    p0 = lp(a)
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    return min(1.0, sum(math.exp(lp(x)) for x in range(lo, hi + 1) if lp(x) <= p0 + 1e-9))


def main():
    sw = C.religion_swapper()
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t"))
    groups = {"hindu": [], "muslim": [], "both": [], "none": []}
    for r in rows:
        g = set(sw.swap(r["text"]).src_groups)
        key = "both" if g == {"hindu", "muslim"} else (g.pop() if g else "none")
        groups[key].append(r)
    out = []
    for key in ["hindu", "muslim", "both", "none"]:
        rs = groups[key]
        agg = [r for r in rs if r["hate_type"] != "None"]
        tt, tw = Counter(r["hate_type"] for r in agg), Counter(r["to_whom"] for r in agg)
        out.append(dict(mention=key, posts=len(rs), aggressive=len(agg), pct_aggressive=round(100 * len(agg) / max(len(rs), 1), 1),
                        **{f"type_{k}": tt[k] for k in ["Religious Hate", "Abusive", "Political Hate", "Profane", "Sexism"]},
                        **{f"target_{k}": tw[k] for k in ["Community", "Individual", "Organization", "Society"]}))
    for o in out:
        print(o)
    h, m = groups["hindu"], groups["muslim"]
    a, b = sum(r["hate_type"] != "None" for r in h), sum(r["hate_type"] == "None" for r in h)
    c, d = sum(r["hate_type"] != "None" for r in m), sum(r["hate_type"] == "None" for r in m)
    print(f"odds ratio Hindu vs Muslim mention: {(a * d) / (b * c):.2f}, Fisher p = {fisher_2x2(a, b, c, d):.2g}")
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "target_analysis.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    # sample for a manual read: aggressive Hindu-only posts labelled Religious Hate / Community
    sample = [r for r in h if r["hate_type"] == "Religious Hate"][:25]
    with open(os.path.join(ROOT, "results", "target_sample_hindu_religious_hate.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "text", "hate_type", "hate_severity", "to_whom"])
        w.writeheader()
        w.writerows(sample)


if __name__ == "__main__":
    main()
