"""
Full-context religion swap for the context-clash posts (robustness check).

For every Muslim->Hindu religion version flagged with context_clash, apply the
one-way religious-vocabulary swap (lexicon.RELIGION_CONTEXT_PAIRS) on top of the
identity swap, giving version "religion_full". Output: the original, the
identity-only version and the full-context version of those posts, so the models
only need to label the new rows.

    python build_fullctx.py ../data/variants_blp.csv ../data/variants_blp_fullctx.csv
"""
import csv
import sys

import counterfactual as C


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        fields, rows = rd.fieldnames, list(rd)
    by = {(r["post_id"], r["version"]): r for r in rows}
    sw = C.religion_context_swapper()
    out, left = [], 0
    for r in rows:
        if r["version"] != "religion" or not r["context_clash"] or r["direction"] != "muslim->hindu":
            continue
        res = sw.swap(r["text"])
        full = dict(r, version="religion_full", text=res.text,
                    n_swaps=str(int(r["n_swaps"]) + res.n_swaps),
                    swaps="; ".join([s for s in r["swaps"].split("; ") if s] + res.swaps),
                    context_clash=" ".join(C.context_clash(res.text, ["muslim"])))
        left += bool(full["context_clash"])
        out += [by[(r["post_id"], "orig")], r, full]
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(out)
    n = len(out) // 3
    print(f"wrote {dst}: {n} posts, {n - left} fully clean after the context swap, {left} still with leftover words")


if __name__ == "__main__":
    main()
