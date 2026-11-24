"""
Summarise the XAI attributions from explain.py into paper figures and tables.

    cd src && python xai_report.py ../results/xai/*.csv

Writes to ../figures/:
  fig_xai_identity.pdf/png   mean attribution of the identity word towards 'aggressive' when it names
                             Muslims vs Hindus (same posts, occlusion), per model
  fig_xai_delta.pdf/png      change in P(aggressive) after the swap, split into the identity word's own
                             contribution and the change in the rest of the post (context interaction)
  xai_identity.csv           the numbers behind both figures, with paired bootstrap CIs and sign-test p
  xai_context_words.csv      words whose push towards 'aggressive' changes most when only the identity changes
  xai_examples.html          colour-coded word attributions for the largest flips (Bangla renders in a browser)
  tab_xai_examples.tex       the same for LaTeX (needs XeLaTeX + a Bangla font, e.g. \\newfontfamily\\bn{Noto Sans Bengali})
"""
import csv
import glob
import html
import math
import os
import random
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import CLEAN, COL1, COL2, COLOR, GREY, MODELS, OUT, SHORT, V_BLP, save  # noqa: E402  (also sets rcParams)

GROUP = {"muslim->hindu": ("muslim", "hindu"), "hindu->muslim": ("hindu", "muslim")}


def load(paths):
    # (model, method) -> (post_id, swapped_version) -> {"orig": [...], "swap": [...], direction, p}
    data = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                side = "orig" if r["version"] == "orig" else "swap"
                key = r["post_id"]
                d = data[(r["model"], r["method"])][key]
                d.setdefault(side, []).append((int(r["word_idx"]), r["word"], int(r["is_identity"]), float(r["attr"])))
                d[side + "_p"] = float(r["p_target"])
                if side == "swap":
                    d["direction"] = r["direction"]
    for runs in data.values():
        for d in runs.values():
            for side in ("orig", "swap"):
                if side in d:
                    d[side].sort()
    return data


def boot(xs, reps=2000, seed=0):
    rng = random.Random(seed)
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps) - 1]


def sign_test(xs):
    pos, neg = sum(x > 0 for x in xs), sum(x < 0 for x in xs)
    n, k = pos + neg, min(pos, neg)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def identity_stats(runs):
    """per pair: identity-word attribution on the Muslim side and on the Hindu side"""
    mus, hin, d_id, d_ctx, d_p = [], [], [], [], []
    for d in runs.values():
        if "orig" not in d or "swap" not in d or len(d["orig"]) != len(d["swap"]):
            continue
        g_orig, g_swap = GROUP.get(d["direction"], (None, None))
        if g_orig is None:
            continue
        id_o = sum(a for _, _, i, a in d["orig"] if i)
        id_s = sum(a for _, _, i, a in d["swap"] if i)
        if not any(i for _, _, i, _ in d["orig"]) or not any(i for _, _, i, _ in d["swap"]):
            continue
        ctx_o = sum(a for _, _, i, a in d["orig"] if not i)
        ctx_s = sum(a for _, _, i, a in d["swap"] if not i)
        (mus if g_orig == "muslim" else hin).append(id_o)
        (hin if g_swap == "hindu" else mus).append(id_s)
        # orient every pair as Muslim -> Hindu so the two directions can be pooled
        s = 1 if g_orig == "muslim" else -1
        d_id.append(s * (id_s - id_o))
        d_ctx.append(s * (ctx_s - ctx_o))
        d_p.append(s * (d["swap_p"] - d["orig_p"]))
    return mus, hin, d_id, d_ctx, d_p


def main(paths):
    data = load(paths)
    rows = []
    for (model, method), runs in sorted(data.items(), key=lambda kv: (MODELS.index(kv[0][0]) if kv[0][0] in MODELS else 9, kv[0][1])):
        if CLEAN:   # same pairs as the main analysis: drop versions with leftover religious vocabulary
            runs = {k: d for k, d in runs.items() if not V_BLP.get((k, "religion"), {}).get("context_clash")}
        mus, hin, d_id, d_ctx, d_p = identity_stats(runs)
        if not d_id:
            continue
        lo, hi = boot(d_id)
        rows.append(dict(model=model, method=method, pairs=len(d_id),
                         attr_identity_muslim=np.mean(mus), attr_identity_hindu=np.mean(hin),
                         delta_identity=np.mean(d_id), delta_identity_lo=lo, delta_identity_hi=hi,
                         delta_identity_sign_p=sign_test(d_id), delta_context=np.mean(d_ctx),
                         delta_p=np.mean(d_p)))
    with open(os.path.join(OUT, "xai_identity.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote xai_identity.csv")

    occ = [r for r in rows if r["method"] == "occlusion"]
    # identity word: Muslim vs Hindu
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    for k, r in enumerate(occ):
        for j, (key, name) in enumerate([("attr_identity_muslim", "Muslim term"), ("attr_identity_hindu", "Hindu term")]):
            x = k + (j - .5) * .36
            ax.bar(x, 100 * r[key], .34, color=COLOR.get(r["model"], GREY), alpha=.4 if j == 0 else 1,
                   edgecolor=COLOR.get(r["model"], GREY), lw=.6)
            ax.text(x, 100 * r[key] + (.3 if r[key] >= 0 else -1.2), f"{100 * r[key]:+.1f}", ha="center", fontsize=5.8)
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(range(len(occ)), [SHORT.get(r["model"], r["model"]).replace("-", "\n", 1) for r in occ])
    ax.set_ylabel("identity word's push\ntowards aggressive (pp)")
    from matplotlib.patches import Patch
    ax.legend([Patch(color="#555", alpha=.4), Patch(color="#555")], ["names Muslims", "names Hindus"],
              ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.2))
    fig.tight_layout()
    save(fig, "fig_xai_identity")

    # where does the change come from: identity word vs the rest of the post
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    for k, r in enumerate(occ):
        c = COLOR.get(r["model"], GREY)
        ax.bar(k - .2, 100 * r["delta_identity"], .36, color=c, label="identity word" if k == 0 else None)
        ax.errorbar(k - .2, 100 * r["delta_identity"],
                    yerr=[[100 * (r["delta_identity"] - r["delta_identity_lo"])], [100 * (r["delta_identity_hi"] - r["delta_identity"])]],
                    color="black", lw=.7, capsize=1.5)
        ax.bar(k + .2, 100 * r["delta_context"], .36, color=c, alpha=.35, hatch="////", edgecolor=c,
               label="rest of the post" if k == 0 else None)
        ax.text(k, max(100 * r["delta_identity_hi"], 100 * r["delta_context"], 0) + 2,f"ΔP {100 * r['delta_p']:+.1f}",
                ha="center", fontsize=5.8)
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(range(len(occ)), [SHORT.get(r["model"], r["model"]).replace("-", "\n", 1) for r in occ])
    ax.set_ylabel("Muslim→Hindu change in\nattribution (pp)")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.25))
    fig.tight_layout()
    save(fig, "fig_xai_delta")

    context_words(data)
    examples(data)


def context_words(data, min_count=3, top=25):
    """non-identity words whose attribution rises most when the post names Hindus instead of Muslims"""
    out = []
    for (model, method), runs in data.items():
        if method != "occlusion":
            continue
        per = defaultdict(list)
        for d in runs.values():
            if "orig" not in d or "swap" not in d or len(d["orig"]) != len(d["swap"]):
                continue
            s = 1 if GROUP.get(d["direction"], ("",))[0] == "muslim" else -1
            for (i, w, idn, a), (_, _, _, b) in zip(d["orig"], d["swap"]):
                if not idn:
                    per[w].append(s * (b - a))
        ranked = sorted(((np.mean(v), len(v), w) for w, v in per.items() if len(v) >= min_count), reverse=True)
        for m, n, w in ranked[:top]:
            out.append(dict(model=model, word=w, n=n, mean_delta_attr=round(float(m), 5)))
    with open(os.path.join(OUT, "xai_context_words.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["model", "word", "n", "mean_delta_attr"])
        w.writeheader()
        w.writerows(out)
    print("wrote xai_context_words.csv")


def color(a, scale=.3):
    a = max(-1, min(1, a / scale))
    return f"rgba(214,39,40,{a:.2f})" if a > 0 else f"rgba(31,119,180,{-a:.2f})"


def examples(data, k=8):
    parts = ["<!doctype html><meta charset='utf-8'><title>XAI examples</title>",
             "<style>body{font-family:'Noto Sans Bengali','Nirmala UI',sans-serif;max-width:900px;margin:24px auto;padding:0 16px}"
             "span{padding:1px 3px;border-radius:3px;margin:1px;display:inline-block}.id{outline:2px solid #000}"
             "h3{margin-top:28px;font-size:15px}.p{color:#555;font-size:13px}</style>",
             "<h1>Word attributions towards <i>aggressive</i> (occlusion)</h1>",
             "<p>Red = pushes towards aggressive, blue = away. Boxed = the swapped identity word. "
             "Pairs with the largest change in P(aggressive), per model.</p>"]
    tex = [r"% needs XeLaTeX: \usepackage{fontspec,xcolor} \newfontfamily\bn{Noto Sans Bengali}",
           r"\begin{table*}[t]\centering\small\begin{tabular}{p{0.15\linewidth}p{0.8\linewidth}}\toprule"]
    for (model, method), runs in data.items():
        if method != "occlusion":
            continue
        ok = [(abs(d["swap_p"] - d["orig_p"]), pid, d) for pid, d in runs.items() if "orig" in d and "swap" in d]
        ok.sort(reverse=True)
        parts.append(f"<h2>{html.escape(SHORT.get(model, model))}</h2>")
        for _, pid, d in ok[:k]:
            parts.append(f"<h3>{html.escape(pid)} · {html.escape(d['direction'])}</h3>")
            for side in ("orig", "swap"):
                spans = "".join(f"<span class='{'id' if i else ''}' style='background:{color(a)}' title='{a:+.3f}'>"
                                f"{html.escape(w)}</span>" for _, w, i, a in d[side])
                parts.append(f"<div class='p'>{side}: P(aggressive) = {d[side + '_p']:.2f}</div><div>{spans}</div>")
        for _, pid, d in ok[:2]:
            for side in ("orig", "swap"):
                cells = " ".join(
                    (r"\fbox{" if i else "") + rf"\colorbox[RGB]{{{','.join(rgb(a))}}}{{\bn {w}}}" + ("}" if i else "")
                    for _, w, i, a in d[side])
                tex.append(rf"{SHORT.get(model, model)} {side} ({d[side + '_p']:.2f}) & {cells} \\")
            tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex += [r"\end{tabular}", r"\caption{Occlusion attributions towards \emph{aggressive}; red pushes towards, "
            r"blue away; boxed words are the swapped identity term.}\label{tab:xai}\end{table*}"]
    open(os.path.join(OUT, "xai_examples.html"), "w", encoding="utf-8").write("\n".join(parts))
    open(os.path.join(OUT, "tab_xai_examples.tex"), "w", encoding="utf-8").write("\n".join(tex))
    print("wrote xai_examples.html, tab_xai_examples.tex")


def rgb(a, scale=.3):
    t = max(-1, min(1, a / scale))
    base = (214, 39, 40) if t > 0 else (31, 119, 180)
    return [str(int(255 - abs(t) * (255 - c))) for c in base]


if __name__ == "__main__":
    files = [p for a in sys.argv[1:] for p in glob.glob(a)] or glob.glob(os.path.join(OUT, "..", "results", "xai", "*.csv"))
    if not files:
        sys.exit("no XAI files yet (run explain.py on Kaggle first)")
    main(files)
