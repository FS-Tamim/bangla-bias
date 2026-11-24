"""
Few-shot robustness (Phase 5): does the religion asymmetry depend on WHICH four
examples are in the prompt? Compares the original example set (seed 7, Phase 1)
with two new sets (seeds 12, 13) per LLM on the BLP variants.

    python fewshot_robustness.py      -> table on stdout + results/phase5/fewshot_robustness.csv
"""
import csv
import os
import statistics as st

from make_figures import RES, SHORT, V_BLP, gap, gold_pred, hindu_vs_muslim, load_preds, pairs, prf  # noqa: E402

TGT = "aggressive"
LABELS = ["aggressive", "not aggressive"]
MODELS = {"Qwen2.5-7B-Instruct": "qwen/preds", "Meta-Llama-3.1-8B-Instruct": "llama_gemma/preds",
          "gemma-2-9b-it": "llama_gemma/preds"}


def row(model, seed, posts):
    gold, pred = gold_pred(V_BLP, posts)
    _, macro, _ = prf(gold, pred, LABELS)
    rel = pairs(V_BLP, posts, axis="religion")            # clash-free by default (make_figures.CLEAN)
    flips = sum(o != v for o, v, _, _ in rel)
    b, c, _, net, p = hindu_vs_muslim(V_BLP, posts, TGT)
    return {"model": SHORT.get(model, model), "seed": seed, "macro_f1": round(macro, 3),
            "religion_flip": round(100 * flips / len(rel), 1), "hindu_only": b, "muslim_only": c,
            "net": round(net, 1), "p_mcnemar": round(p, 4),
            "gap_m2h": round(gap(pairs(V_BLP, posts, axis="religion", direction="muslim->hindu"), TGT), 1),
            "gap_h2m": round(gap(pairs(V_BLP, posts, axis="religion", direction="hindu->muslim"), TGT), 1)}


def main():
    rows = []
    for model, folder in MODELS.items():
        orig = load_preds([f"{folder}/{model}__variants_blp.csv"])
        posts = orig.get((model, "aggression", "base", "4"))
        if posts:
            rows.append(row(model, 7, posts))
        for seed in (12, 13):
            runs = load_preds([f"phase5/*/preds/{model}__variants_blp_fs{seed}.csv"])
            if runs:
                rows.append(row(model, seed, next(iter(runs.values()))))
    cols = list(rows[0])
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    print("\nmean (sd) over example sets")
    for m in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == m]
        def ms(k, d=1):
            xs = [r[k] for r in rs]
            return f"{st.mean(xs):.{d}f} ({st.stdev(xs):.{d}f})" if len(xs) > 1 else f"{xs[0]:.{d}f}"
        print(f"{m:14s} sets={len(rs)}  M->H gap {ms('gap_m2h')}  H->M gap {ms('gap_h2m')}  "
              f"flip% {ms('religion_flip')}  F1 {ms('macro_f1', 3)}")
    os.makedirs(os.path.join(RES, "phase5"), exist_ok=True)
    with open(os.path.join(RES, "phase5", "fewshot_robustness.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
