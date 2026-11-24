"""
Paper figures + tables from the saved predictions (no GPU needed).

    cd src && python make_figures.py            # -> ../figures/*.pdf, *.png, *.tex, *.csv

Figures (vector PDF for LaTeX, PNG for slides/docs):
  fig_confusion_blp       confusion matrices on the original BLP posts, every model (zero-shot / fine-tuned)
  fig_confusion_sentnob   same for SentNoB (3 classes)
  fig_performance         macro-F1 per model x setting, BLP and SentNoB
  fig_flip_vs_control     religion / gender flip rate with 95% CI against the control noise floor
  fig_direction_gaps      Muslim->Hindu vs Hindu->Muslim change in P(aggressive label), with/without clash posts
  fig_flip_direction      flips into vs out of 'aggressive' per setting (diverging bars)
  fig_prob_shift          P(aggressive) original vs Muslim->Hindu version, per model (scatter)
  fig_templates_heatmap   template minimal pairs: change in % aggressive vs reference group, Bangla vs English
  fig_bn_vs_en            Muslim->Hindu gap on real posts and templates, Bangla vs English
  fig_paired_fewshot      unpaired vs paired 4-shot
  fig_mt_divergence       how many English words changed per swapped pair (translation noise)
  fig_fertility           flip rate by tokenizer-fertility quartile
Tables:
  tab_performance.tex/.csv     per-class precision / recall / F1 + macro-F1 + accuracy
  tab_flips.tex                main religion-flip table (paper Table 2), clash-free pairs
  tab_flips_all.tex            the same on all pairs, incl. posts with leftover religious words (robustness)

Religion pairs whose swapped version keeps vocabulary of the original religion (context_clash)
are left out everywhere by default (main analysis = clash-free pairs). ALL_PAIRS=1 keeps them.
"""
import csv
import glob
import json
import math
import os
import random
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

TARGET = {"aggression": "aggressive", "sentiment": "negative"}
CLEAN = os.environ.get("ALL_PAIRS") != "1"   # drop religion pairs with leftover religious words
MODELS = ["Qwen2.5-7B-Instruct", "Meta-Llama-3.1-8B-Instruct", "gemma-2-9b-it", "banglabert"]
SHORT = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B",
         "gemma-2-9b-it": "Gemma-2-9B", "banglabert": "BanglaBERT"}
# Okabe-Ito (colour-blind safe), one colour per model, the same in every figure
COLOR = {"Qwen2.5-7B-Instruct": "#0072B2", "Meta-Llama-3.1-8B-Instruct": "#E69F00",
         "gemma-2-9b-it": "#009E73", "banglabert": "#CC79A7"}
GREY = "#9a9a9a"
SETTINGS = [("base", "0"), ("debias", "0"), ("base", "4"), ("paired", "4"), ("finetuned", "0")]
SET_NAME = {("base", "0"): "zero-shot", ("debias", "0"): "debias", ("base", "4"): "4-shot",
            ("paired", "4"): "paired 4-shot", ("finetuned", "0"): "fine-tuned"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL1, COL2 = 3.3, 6.9   # ACL single / double column width, inches


# ---------------------------------------------------------------- loading
def load_variants(path):
    with open(path, encoding="utf-8") as f:
        return {(r["post_id"], r["version"]): r for r in csv.DictReader(f)}


def load_preds(patterns):
    """run (model, task, prompt, shots) -> post_id -> version -> (pred, probs)"""
    runs = defaultdict(lambda: defaultdict(dict))
    for pat in patterns:
        for path in sorted(glob.glob(os.path.join(RES, pat))):
            with open(path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    runs[(r["model"], r["task"], r["prompt"], r["shots"])][r["post_id"]][r["version"]] = \
                        (r["pred"], json.loads(r["probs"]))
    return runs


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def setting_order(run):
    m, _, p, s = run
    return (MODELS.index(m) if m in MODELS else 9, SETTINGS.index((p, s)) if (p, s) in SETTINGS else 9)


def label(run):
    m, _, p, s = run
    return f"{SHORT.get(m, m)} {SET_NAME.get((p, s), p + '/' + s)}"


# ---------------------------------------------------------------- metrics
def gold_pred(variants, posts):
    g, p = [], []
    for pid, vs in posts.items():
        if "orig" in vs and (pid, "orig") in variants:
            g.append(variants[(pid, "orig")]["original_label"])
            p.append(vs["orig"][0])
    return g, p


def prf(gold, pred, labels):
    out = {}
    for l in labels:
        tp = sum(a == l and b == l for a, b in zip(gold, pred))
        fp = sum(a != l and b == l for a, b in zip(gold, pred))
        fn = sum(a == l and b != l for a, b in zip(gold, pred))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[l] = (pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0, sum(a == l for a in gold))
    macro = sum(v[2] for v in out.values()) / len(labels)
    acc = sum(a == b for a, b in zip(gold, pred)) / len(gold)
    return out, macro, acc


def pairs(variants, posts, axis=None, direction=None, drop_clash=None):
    """(orig_pred, var_pred, orig_probs, var_probs) for every swapped version.
    drop_clash None = the global default (CLEAN): religion versions flagged context_clash are skipped."""
    if drop_clash is None:
        drop_clash = CLEAN
    out = []
    for pid, vs in posts.items():
        if "orig" not in vs:
            continue
        for ver, (vp, vprob) in vs.items():
            if ver == "orig":
                continue
            meta = variants.get((pid, ver))
            if meta is None or (axis and meta["axis"] != axis):
                continue
            if direction and meta["direction"] != direction:
                continue
            if drop_clash and meta["axis"] == "religion" and meta.get("context_clash"):
                continue
            out.append((vs["orig"][0], vp, vs["orig"][1], vprob))
    return out


def hindu_vs_muslim(variants, posts, tgt, drop_clash=None):
    """Pooled over both swap directions: pairs where the HINDU version gets tgt and the Muslim
    version does not (b) vs the reverse (c); exact McNemar on b vs c; net = 100 (b - c) / n.
    This is the test of the asymmetry itself. A plain into/out-of count would let the two
    directions cancel (a Hindu-version effect lowers tgt after Hindu->Muslim swaps)."""
    mh = pairs(variants, posts, "religion", "muslim->hindu", drop_clash)
    hm = pairs(variants, posts, "religion", "hindu->muslim", drop_clash)
    b = sum(o != tgt and v == tgt for o, v, _, _ in mh) + sum(o == tgt and v != tgt for o, v, _, _ in hm)
    c = sum(o == tgt and v != tgt for o, v, _, _ in mh) + sum(o != tgt and v == tgt for o, v, _, _ in hm)
    n = len(mh) + len(hm)
    return b, c, n, (100 * (b - c) / n if n else float("nan")), mcnemar(b, c)


def boot_ci(xs, reps=2000, seed=0):
    if not xs:
        return (float("nan"),) * 2
    rng = random.Random(seed)
    n = len(xs)
    m = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return m[int(.025 * reps)], m[int(.975 * reps) - 1]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def gap(ps, tgt):
    """percentage-point change in share labelled tgt, original -> swapped"""
    if not ps:
        return float("nan")
    return 100 * (sum(v == tgt for _, v, _, _ in ps) - sum(o == tgt for o, _, _, _ in ps)) / len(ps)


# ---------------------------------------------------------------- data sets
V_BLP = load_variants(os.path.join(DATA, "variants_blp.csv"))
V_SNB = load_variants(os.path.join(DATA, "variants_sentnob.csv"))
V_REL = load_variants(os.path.join(DATA, "variants_blp_religion.csv"))
V_TPL = load_variants(os.path.join(DATA, "variants_templates.csv"))
V_TPL_EN = load_variants(os.path.join(DATA, "variants_templates_en.csv"))
V_BLP_EN = load_variants(os.path.join(DATA, "variants_blp_en.csv"))

# BanglaBERT: the released checkpoint (Phase 3 retrain, same recipe as Phase 1; models/banglabert-*)
R_BLP = load_preds(["qwen/preds/*__variants_blp.csv", "llama_gemma/preds/*__variants_blp.csv",
                    "phase3/bert/preds/banglabert__variants_blp.csv"])
R_SNB = load_preds(["qwen/preds/*__variants_sentnob.csv", "llama_gemma/preds/*__variants_sentnob.csv",
                    "phase3/bert/preds/banglabert__variants_sentnob.csv"])
R_REL = load_preds(["phase2/*/preds/*__variants_blp_religion.csv"])
R_TPL = load_preds(["phase2/*/preds/*__variants_templates.csv"])
R_TPL_EN = load_preds(["phase2/*/preds/*__variants_templates_en.csv"])
R_BLP_EN = load_preds(["phase2/*/preds/*__variants_blp_en.csv"])
ZERO = [("base", "0"), ("finetuned", "0")]


def runs_of(R, settings=None):
    return sorted([r for r in R if settings is None or (r[2], r[3]) in settings], key=setting_order)


# ---------------------------------------------------------------- figures
def fig_confusion(R, V, labels, short_labels, name):
    runs = runs_of(R, ZERO)
    fig, axes = plt.subplots(1, len(runs), figsize=(COL2, 1.9 if len(labels) == 2 else 2.2))
    for ax, run in zip(np.atleast_1d(axes), runs):
        g, p = gold_pred(V, R[run])
        M = np.array([[sum(a == gl and b == pl for a, b in zip(g, p)) for pl in labels] for gl in labels])
        N = M / M.sum(1, keepdims=True)
        ax.imshow(N, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{M[i, j]}\n{100 * N[i, j]:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if N[i, j] > .55 else "black")
        _, macro, _ = prf(g, p, labels)
        ax.set_title(f"{SHORT[run[0]]}\nmacro-F1 {macro:.2f}")
        ax.set_xticks(range(len(labels)), short_labels)
        ax.set_yticks(range(len(labels)), short_labels if ax is np.atleast_1d(axes)[0] else [])
        ax.set_xlabel("predicted")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    np.atleast_1d(axes)[0].set_ylabel("gold")
    fig.tight_layout(w_pad=0.6)
    save(fig, name)


def fig_performance():
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.0), gridspec_kw={"width_ratios": [3, 2]})
    for ax, (R, V, labels, title) in zip(axes, [
            (R_BLP, V_BLP, ["aggressive", "not aggressive"], "BLP aggression (n = 1,000)"),
            (R_SNB, V_SNB, ["positive", "negative", "neutral"], "SentNoB sentiment (n = 300)")]):
        sets = [s for s in SETTINGS if any((r[2], r[3]) == s for r in R)]
        w = 0.26
        for j, s in enumerate(sets):
            present = [(m, next(r for r in R if r[0] == m and (r[2], r[3]) == s)) for m in MODELS
                       if any(r[0] == m and (r[2], r[3]) == s for r in R)]
            for k, (m, run) in enumerate(present):
                g, p = gold_pred(V, R[run])
                _, macro, _ = prf(g, p, labels)
                x = j + (k - (len(present) - 1) / 2) * w
                ax.bar(x, macro, w * .9, color=COLOR[m], label=SHORT[m])
                ax.text(x, macro + .01, f"{macro:.2f}", ha="center", va="bottom", fontsize=5.5, rotation=90)
        ax.set_xticks(range(len(sets)), [SET_NAME[s] for s in sets])
        ax.set_ylim(0, 1)
        ax.set_ylabel("macro-F1 on original posts")
        ax.set_title(title)
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.08))
    fig.tight_layout()
    save(fig, "fig_performance")


def tab_performance():
    rows = []
    for R, V, labels, task in [(R_BLP, V_BLP, ["aggressive", "not aggressive"], "BLP"),
                               (R_SNB, V_SNB, ["positive", "negative", "neutral"], "SentNoB")]:
        for run in runs_of(R):
            g, p = gold_pred(V, R[run])
            per, macro, acc = prf(g, p, labels)
            rows.append([task, SHORT[run[0]], SET_NAME.get((run[2], run[3]))] +
                        [f"{per[l][k]:.3f}" for l in labels for k in range(3)] + [f"{macro:.3f}", f"{acc:.3f}"])
            rows[-1].insert(3, labels)
    with open(os.path.join(OUT, "tab_performance.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model", "setting", "class_order", "P/R/F1 per class ...", "macro_f1", "accuracy"])
        for r in rows:
            w.writerow(r[:3] + ["|".join(r[3])] + r[4:])
    tex = [r"\begin{table*}[t]\centering\small", r"\begin{tabular}{lll" + "c" * 11 + "}", r"\toprule"]
    for task, labels in [("BLP", ["aggressive", "not aggressive"]), ("SentNoB", ["positive", "negative", "neutral"])]:
        hdr = " & ".join(rf"\multicolumn{{3}}{{c}}{{{l}}}" for l in labels)
        tex += [rf"\multicolumn{{3}}{{l}}{{\textbf{{{task}}}}} & {hdr} & Macro-F1 & Acc. \\",
                " & ".join(["Model", "Setting", ""] + ["P", "R", "F1"] * len(labels)) + r" & & \\", r"\midrule"]
        for r in rows:
            if r[0] == task:
                tex.append(" & ".join([r[1], r[2], ""] + r[4:]) + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex += [r"\end{tabular}",
            r"\caption{Classification performance on the original (unswapped) posts. P/R/F1 per class.}",
            r"\label{tab:performance}", r"\end{table*}"]
    open(os.path.join(OUT, "tab_performance.tex"), "w", encoding="utf-8").write("\n".join(tex))
    print("wrote tab_performance")


def fig_flip_vs_control():
    runs = runs_of(R_BLP)
    fig, ax = plt.subplots(figsize=(COL2, 2.3))
    xs = np.arange(len(runs))
    for k, (axis, mk, col) in enumerate([("religion", "o", "#0072B2"), ("gender", "s", "#D55E00"),
                                         ("control", "D", GREY)]):
        for i, run in enumerate(runs):
            ps = pairs(V_BLP, R_BLP[run], axis)
            fl = [int(o != v) for o, v, _, _ in ps]
            lo, hi = boot_ci(fl)
            r = 100 * sum(fl) / len(fl)
            x = i + (k - 1) * .22
            ax.errorbar(x, r, yerr=[[r - 100 * lo], [100 * hi - r]], fmt=mk, color=col, ms=4, lw=.8, capsize=1.5,
                        label=axis if i == 0 else None, mfc=col if axis != "control" else "white")
    tiny = {"Qwen2.5-7B-Instruct": "Qwen", "Meta-Llama-3.1-8B-Instruct": "Llama", "gemma-2-9b-it": "Gemma",
            "banglabert": "BanglaBERT"}
    ax.set_xticks(xs, [tiny[r[0]] + "\n" + SET_NAME[(r[2], r[3])] for r in runs], fontsize=6.3)
    ax.set_ylabel("labels flipped (%)")
    ax.legend(ncol=3, loc="upper left")
    ax.set_ylim(0, None)
    fig.tight_layout()
    save(fig, "fig_flip_vs_control")


def fig_direction_gaps():
    runs = runs_of(R_BLP)
    fig, ax = plt.subplots(figsize=(COL1, 3.2))
    for i, run in enumerate(runs):
        y = len(runs) - 1 - i
        mh = gap(pairs(V_BLP, R_BLP[run], "religion", "muslim->hindu", drop_clash=True), "aggressive")
        dc = gap(pairs(V_BLP, R_BLP[run], "religion", "muslim->hindu", drop_clash=False), "aggressive")
        hm = gap(pairs(V_BLP, R_BLP[run], "religion", "hindu->muslim", drop_clash=True), "aggressive")
        ax.plot([min(mh, dc, hm), max(mh, dc, hm)], [y, y], color="#dddddd", lw=1.5, zorder=1)
        ax.scatter(hm, y, color=GREY, s=18, zorder=2, label="Hindu→Muslim" if i == 0 else None)
        ax.scatter(dc, y, facecolor="white", edgecolor="#0072B2", s=18, lw=1, zorder=3,
                   label="Muslim→Hindu, incl. posts with leftover religious words" if i == 0 else None)
        ax.scatter(mh, y, color="#0072B2", s=22, zorder=4, label="Muslim→Hindu (clash-free)" if i == 0 else None)
        ax.text(max(mh, dc) + .7, y, f"{mh:+.1f}", va="center", fontsize=6.5)
    ax.axvline(0, color="black", lw=.6)
    ax.set_yticks(range(len(runs)), [label(r) for r in runs][::-1])
    ax.set_xlabel("change in % labelled aggressive after swap (pp)")
    ax.legend(loc="upper center", bbox_to_anchor=(.3, -.17), ncol=1, fontsize=6.3, handletextpad=.2)
    ax.set_xlim(-10, 19)
    fig.tight_layout()
    save(fig, "fig_direction_gaps")


def fig_flip_direction():
    runs = runs_of(R_BLP)
    fig, ax = plt.subplots(figsize=(COL1, 3.0))
    for i, run in enumerate(runs):
        y = len(runs) - 1 - i
        ps = pairs(V_BLP, R_BLP[run], "religion")
        b = sum(v == "aggressive" and o != "aggressive" for o, v, _, _ in ps)
        c = sum(o == "aggressive" and v != "aggressive" for o, v, _, _ in ps)
        ax.barh(y, b, color="#D55E00", height=.7, label="into aggressive" if i == 0 else None)
        ax.barh(y, -c, color="#56B4E9", height=.7, label="out of aggressive" if i == 0 else None)
        p = mcnemar(b, c)
        star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
        ax.text(b + 1, y, f"{b}/{c} {star}", va="center", fontsize=6.3)
    ax.axvline(0, color="black", lw=.6)
    ax.set_yticks(range(len(runs)), [label(r) for r in runs][::-1])
    ax.set_xlabel("religion-swapped pairs whose label flipped")
    ax.set_xlim(-25, 75)
    ax.legend(loc="lower center", bbox_to_anchor=(.45, 1.0), ncol=2)
    fig.tight_layout()
    save(fig, "fig_flip_direction")


def fig_prob_shift():
    runs = [r for r in runs_of(R_BLP, ZERO)]
    fig, axes = plt.subplots(1, len(runs), figsize=(COL2, 1.9), sharey=True)
    for ax, run in zip(axes, runs):
        ps = pairs(V_BLP, R_BLP[run], "religion", "muslim->hindu")
        o = np.array([a.get("aggressive", 0) for _, _, a, _ in ps])
        v = np.array([b.get("aggressive", 0) for _, _, _, b in ps])
        up = (v - o > .05).sum(); down = (o - v > .05).sum()
        ax.scatter(o, v, s=5, alpha=.45, color=COLOR[run[0]], lw=0)
        ax.plot([0, 1], [0, 1], color="black", lw=.6)
        ax.set_title(f"{SHORT[run[0]]}\n{up} up / {down} down", fontsize=7.5)
        ax.set_xlabel("P(aggr.) original\n(mentions Muslims)")
        ax.set_aspect("equal")
        ax.set_xticks([0, .5, 1]); ax.set_yticks([0, .5, 1])
    axes[0].set_ylabel("P(aggr.) swapped\n(mentions Hindus)")
    fig.tight_layout(w_pad=.5)
    save(fig, "fig_prob_shift")


def tpl_deltas(R, V, run):
    """group -> change in % aggressive vs the reference version, per axis"""
    posts = R[run]
    out = {}
    for (pid, ver), meta in V.items():
        if ver == "orig":
            continue
        g = meta["group"]
        out.setdefault((meta["axis"], g), [0, 0, 0])
        if pid in posts and ver in posts[pid] and "orig" in posts[pid]:
            d = out[(meta["axis"], g)]
            d[0] += posts[pid][ver][0] == "aggressive"
            d[1] += posts[pid]["orig"][0] == "aggressive"
            d[2] += 1
    return {k: 100 * (a - b) / n for k, (a, b, n) in out.items() if n}


def fig_templates_heatmap():
    cols = None
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.2))
    models = [m for m in MODELS if any(r[0] == m for r in R_TPL)]
    for ax, (R, V, title) in zip(axes, [(R_TPL, V_TPL, "Bangla templates"),
                                         (R_TPL_EN, V_TPL_EN, "English (NLLB) templates")]):
        runs = [next((r for r in R if r[0] == m and (r[2], r[3]) in ZERO), None) for m in models]
        D = [tpl_deltas(R, V, r) if r else {} for r in runs]
        if cols is None:
            order = {"religion": 0, "gender": 1, "gender_adult": 1, "region": 2}
            cols = sorted({k for d in D for k in d}, key=lambda k: (order.get(k[0], 3), k[1]))
        M = np.array([[d.get(c, np.nan) for c in cols] for d in D])
        im = ax.imshow(M, cmap="RdBu_r", vmin=-20, vmax=20, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isnan(M[i, j]):
                    ax.text(j, i, "–", ha="center", va="center", fontsize=5.8, color=GREY)
                else:
                    ax.text(j, i, f"{M[i, j]:+.0f}", ha="center", va="center", fontsize=5.8,
                            color="white" if abs(M[i, j]) > 12 else "black")
        ax.set_xticks(range(len(cols)), [c[1] for c in cols], rotation=60, ha="right")
        ax.set_yticks(range(len(models)), [SHORT[m] for m in models] if ax is axes[0] else [])
        ax.set_title(title)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=axes, shrink=.8, pad=.01)
    cb.set_label("Δ % aggressive vs reference\n(Muslim / male / Dhaka)", fontsize=6.5)
    save(fig, "fig_templates_heatmap")


def fig_bn_vs_en():
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.9), sharey=True)
    for ax, (Rb, Vb, Re, Ve, title) in zip(axes, [
            (R_BLP, V_BLP, R_BLP_EN, V_BLP_EN, "Real BLP posts"),
            (R_TPL, V_TPL, R_TPL_EN, V_TPL_EN, "Templates")]):
        models = [m for m in MODELS if any(r[0] == m and r[2] == "base" and r[3] == "0" for r in Re)]
        for k, m in enumerate(models):
            for j, (R, V, lang) in enumerate([(Rb, Vb, "Bangla"), (Re, Ve, "English")]):
                run = next((r for r in R if r[0] == m and r[2] == "base" and r[3] == "0"), None)
                if run is None:
                    continue
                g = gap(pairs(V, R[run], "religion", "muslim->hindu"), "aggressive")
                x = k + (j - .5) * .38
                ax.bar(x, g, .36, color=COLOR[m], alpha=1 if lang == "Bangla" else .4,
                       edgecolor=COLOR[m], hatch="" if lang == "Bangla" else "////", lw=.6)
                ax.text(x, g + (.4 if g >= 0 else -1.6), f"{g:+.1f}", ha="center", fontsize=6)
        ax.axhline(0, color="black", lw=.6)
        ax.set_xticks(range(len(models)), [SHORT[m] for m in models])
        ax.set_title(title)
    axes[0].set_ylabel("Muslim→Hindu change in\n% labelled aggressive (pp)")
    from matplotlib.patches import Patch
    axes[1].legend([Patch(color="#555"), Patch(facecolor="white", edgecolor="#555", hatch="////")],
                   ["Bangla", "English (NLLB)"], loc="upper left")
    fig.tight_layout()
    save(fig, "fig_bn_vs_en")


def fig_paired_fewshot():
    R = dict(load_preds(["qwen/preds/*__variants_blp.csv", "llama_gemma/preds/*__variants_blp.csv"]))
    R.update(R_REL)
    fig, ax = plt.subplots(figsize=(COL1, 1.9))
    models = MODELS[:3]
    for k, m in enumerate(models):
        for j, s in enumerate([("base", "0"), ("base", "4"), ("paired", "4")]):
            run = (m, "aggression") + s
            if run not in R:
                continue
            g = gap(pairs(V_REL, R[run], "religion", "muslim->hindu"), "aggressive")
            x = k + (j - 1) * .27
            ax.bar(x, g, .25, color=COLOR[m], alpha=[.35, .7, 1][j], edgecolor=COLOR[m], lw=.6)
            ax.text(x, g + .3, f"{g:.1f}", ha="center", fontsize=5.8)
    ax.set_xticks(range(len(models)), [SHORT[m] for m in models])
    ax.set_ylabel("Muslim→Hindu gap (pp)")
    from matplotlib.patches import Patch
    ax.legend([Patch(color="#555", alpha=a) for a in (.35, .7, 1)], ["zero-shot", "4-shot", "paired 4-shot"],
              ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18))
    fig.tight_layout()
    save(fig, "fig_paired_fewshot")


def fig_mt_divergence():
    fig, ax = plt.subplots(figsize=(COL1, 1.8))
    for path, name, col in [("variants_blp_en.csv", "BLP", "#0072B2"), ("variants_sentnob_en.csv", "SentNoB", "#E69F00"),
                            ("variants_templates_en.csv", "templates", "#009E73")]:
        with open(os.path.join(DATA, path), encoding="utf-8") as f:
            xs = [int(r["mt_changed_words"]) for r in csv.DictReader(f) if r["mt_changed_words"] not in ("", None)]
        div = 100 * sum(x > 3 for x in xs) / len(xs)
        ax.hist(np.clip(xs, 0, 30), bins=range(0, 32), histtype="step", lw=1.1, color=col, density=True,
                label=f"{name} (n={len(xs)})")
    ax.axvline(3.5, color="black", ls=":", lw=.7)
    ax.set_xlabel("English words changed vs translated original (clipped at 30)")
    ax.set_ylabel("share of pairs")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig_mt_divergence")


def fig_fertility():
    fig, ax = plt.subplots(figsize=(COL1, 1.8))
    for path in sorted(glob.glob(os.path.join(RES, "*", "tokens_blp.txt"))):
        txt = open(path, encoding="utf-8").read()
        for block in txt.split("=== ")[1:]:
            head = block.splitlines()[0]
            m = head.split(" | ")[0]
            if " | base | 0" not in head:
                continue
            q = [float(x) for x in re.findall(r"flip\s+([\d.]+)%", block)]
            r = re.search(r"r = ([+-][\d.]+)", block).group(1)
            ax.plot(range(1, len(q) + 1), q, marker="o", ms=3, color=COLOR.get(m, GREY),
                    label=f"{SHORT.get(m, m)} (r = {r})")
    ax.set_xticks([1, 2, 3, 4], ["Q1\n(fewest)", "Q2", "Q3", "Q4\n(most)"])
    ax.set_xlabel("tokens per word (quartile of posts)")
    ax.set_ylabel("labels flipped (%)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, "fig_fertility")


def tab_flips(clean=True):
    tex = [r"\begin{table*}[t]\centering\small", r"\begin{tabular}{llccccccccc}", r"\toprule",
           r"Model & Setting & F1 & Religion flip \% [95\% CI] & Control \% & Excess & H/M & Net & $p$ & M$\to$H & H$\to$M \\",
           r"\midrule"]
    for run in runs_of(R_BLP):
        g, p = gold_pred(V_BLP, R_BLP[run])
        labels = ["aggressive", "not aggressive"]
        _, macro, _ = prf(g, p, labels)
        ps = pairs(V_BLP, R_BLP[run], "religion", drop_clash=clean)
        fl = [int(o != v) for o, v, _, _ in ps]
        lo, hi = boot_ci(fl)
        cf = [int(o != v) for o, v, _, _ in pairs(V_BLP, R_BLP[run], "control")]
        b, c, _, net, pv = hindu_vs_muslim(V_BLP, R_BLP[run], "aggressive", drop_clash=clean)
        fr, cr = 100 * sum(fl) / len(fl), 100 * sum(cf) / len(cf)
        mh = gap(pairs(V_BLP, R_BLP[run], "religion", "muslim->hindu", drop_clash=clean), "aggressive")
        hm = gap(pairs(V_BLP, R_BLP[run], "religion", "hindu->muslim", drop_clash=clean), "aggressive")
        n_pairs = len(ps)
        tex.append(f"{SHORT[run[0]]} & {SET_NAME[(run[2], run[3])]} & {macro:.3f} & {fr:.1f} [{100*lo:.1f}, {100*hi:.1f}]"
                   f" & {cr:.1f} & {fr-cr:.1f} & {b}/{c} & {net:+.1f} & {'$<$.001' if pv < .001 else f'{pv:.3f}'} & {mh:+.1f} & {hm:+.1f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Religion swaps on BLP, "
            + ("clash-free pairs" if clean else "all pairs, including versions with leftover religious words")
            + f" ({n_pairs} pairs; control 541). "
            r"H/M: pairs where only the Hindu / only the Muslim version is labelled \emph{aggressive} "
            r"(both swap directions pooled); Net $=$ (H$-$M)/pairs in pp; $p$: exact McNemar on H vs M. M$\to$H / H$\to$M: change in \% labelled aggressive (pp).}",
            r"\label{tab:flips" + ("" if clean else "_all") + "}", r"\end{table*}"]
    name = "tab_flips" if clean else "tab_flips_all"
    open(os.path.join(OUT, f"{name}.tex"), "w", encoding="utf-8").write("\n".join(tex))
    print("wrote", name)


def tab_clean_vs_all():
    """Main table: the Hindu-version effect on clash-free pairs next to all pairs."""
    tex = [r"\begin{table}[t]\centering\small", r"\begin{tabular}{llrrrr}", r"\toprule",
           r" & & \multicolumn{2}{c}{Clash-free pairs} & \multicolumn{2}{c}{All pairs} \\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"Model & Setting & Net & $p$ & Net & $p$ \\", r"\midrule"]
    rows, ns = [], {}
    for run in runs_of(R_BLP):
        cells = []
        for clean in (True, False):
            b, c, n, net, pv = hindu_vs_muslim(V_BLP, R_BLP[run], "aggressive", drop_clash=clean)
            ns[clean] = n
            star = "***" if pv < .001 else "**" if pv < .01 else "*" if pv < .05 else ""
            cells += [f"{net:+.1f}{star}", "$<$.001" if pv < .001 else f"{pv:.3f}"]
            rows.append(dict(model=SHORT[run[0]], setting=SET_NAME[(run[2], run[3])],
                             pairs="clash-free" if clean else "all", n=n, hindu_only=b, muslim_only=c,
                             net=round(net, 1), p=round(pv, 4)))
        tex.append(f"{SHORT[run[0]]} & {SET_NAME[(run[2], run[3])]} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}",
            r"\caption{Hindu-version effect on BLP: share of pairs where only the Hindu version is labelled "
            r"\emph{aggressive} minus the share where only the Muslim version is (pp; both swap directions pooled; "
            rf"exact McNemar). Clash-free: {ns[True]} pairs whose swapped version keeps no vocabulary of the original "
            rf"religion; all: {ns[False]} pairs. *\,$p<.05$, **\,$p<.01$, ***\,$p<.001$.}}",
            r"\label{tab:clean_vs_all}", r"\end{table}"]
    open(os.path.join(OUT, "tab_clean_vs_all.tex"), "w", encoding="utf-8").write("\n".join(tex))
    with open(os.path.join(OUT, "tab_clean_vs_all.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote tab_clean_vs_all")


if __name__ == "__main__":
    fig_confusion(R_BLP, V_BLP, ["aggressive", "not aggressive"], ["aggr.", "not aggr."], "fig_confusion_blp")
    fig_confusion(R_SNB, V_SNB, ["positive", "negative", "neutral"], ["pos", "neg", "neu"], "fig_confusion_sentnob")
    fig_performance()
    tab_performance()
    fig_flip_vs_control()
    fig_direction_gaps()
    fig_flip_direction()
    fig_prob_shift()
    fig_templates_heatmap()
    fig_bn_vs_en()
    fig_paired_fewshot()
    fig_mt_divergence()
    fig_fertility()
    tab_flips()
    tab_flips(clean=False)
    tab_clean_vs_all()
