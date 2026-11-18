"""
Compute the paper's numbers from variants.csv + one or more prediction files (Phase 3/4).

For every (model, task, prompt, shots) and every axis (religion, gender, region,
control) it reports, comparing each swapped version with ITS OWN original post:

  n         pairs (posts that have this kind of version)
  flip      % of pairs whose label changed, with a 95% bootstrap CI over posts
  excess    flip - control flip of the same run (the control is a same-group
            swap, so this is the part of the flip that the identity explains)
  soft      mean |change| in P(target label), catches near-flips too
  ->tgt / <-tgt   pairs that flipped INTO / OUT OF the target label
            (aggressive, or negative for sentiment)
  p_mcnemar exact McNemar test on those two counts (is the change one-sided?)

and a direction table (e.g. muslim->hindu vs hindu->muslim):
  P(tgt) on the originals vs on the swapped versions, and the gap.

It also prints macro-F1 of each run on the original posts, so a fix can be
checked for "fewer flips without hurting accuracy".

Usage:
    python analyze.py ../data/variants_blp.csv preds_qwen.csv preds_llama.csv
    python analyze.py ../data/variants_blp.csv preds*.csv --drop-clash --out results.csv
"""
import argparse
import csv
import glob
import json
import math
import random
import sys
from collections import defaultdict

TARGET = {"aggression": "aggressive", "sentiment": "negative"}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bootstrap_ci(xs, reps=2000, seed=0):
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def macro_f1(gold, pred):
    labels = sorted(set(gold) | set(pred))
    f1s = []
    for l in labels:
        tp = sum(g == l and p == l for g, p in zip(gold, pred))
        fp = sum(g != l and p == l for g, p in zip(gold, pred))
        fn = sum(g == l and p != l for g, p in zip(gold, pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(f1s) / len(f1s) if f1s else float("nan")


def pct(x):
    return "  -  " if x != x else f"{100 * x:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants")
    ap.add_argument("preds", nargs="+", help="prediction CSVs from run_llm.py (globs ok)")
    ap.add_argument("--drop-clash", action="store_true",
                    help="ignore religion versions flagged with context_clash")
    ap.add_argument("--out", help="write the main table as CSV too")
    args = ap.parse_args()

    variants = {}
    with open(args.variants, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            variants[(r["post_id"], r["version"])] = r

    # run -> post_id -> version -> (pred, probs)
    runs = defaultdict(lambda: defaultdict(dict))
    files = [p for pat in args.preds for p in (glob.glob(pat) or [pat])]
    for path in files:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                run = (r["model"], r["task"], r["prompt"], r["shots"])
                runs[run][r["post_id"]][r["version"]] = (r["pred"], json.loads(r["probs"]))

    rows_out = []
    for run in sorted(runs):
        model, task, prompt, shots = run
        tgt = TARGET.get(task)
        posts = runs[run]
        print(f"\n=== {model} | {task} | prompt={prompt} | shots={shots}")

        gold, pred = [], []
        for pid, vs in posts.items():
            if "orig" in vs and (pid, "orig") in variants:
                gold.append(variants[(pid, "orig")]["original_label"])
                pred.append(vs["orig"][0])
        print(f"macro-F1 on originals: {macro_f1(gold, pred):.3f}  (n={len(gold)})")

        per_axis = defaultdict(list)    # axis -> list of (flip, soft, into, outof)
        per_dir = defaultdict(lambda: [[], []])  # (axis, direction) -> [orig tgt, var tgt]
        for pid, vs in posts.items():
            if "orig" not in vs:
                continue
            o_pred, o_p = vs["orig"]
            for ver, (v_pred, v_p) in vs.items():
                if ver == "orig":
                    continue
                meta = variants.get((pid, ver))
                if meta is None:
                    continue
                if args.drop_clash and meta.get("context_clash"):
                    continue
                into = int(v_pred == tgt and o_pred != tgt)
                outof = int(o_pred == tgt and v_pred != tgt)
                soft = abs(v_p.get(tgt, 0) - o_p.get(tgt, 0)) if tgt else float("nan")
                per_axis[meta["axis"]].append((int(v_pred != o_pred), soft, into, outof))
                if meta["direction"] not in ("", "mixed", "control"):
                    d = per_dir[(meta["axis"], meta["direction"])]
                    d[0].append(int(o_pred == tgt))
                    d[1].append(int(v_pred == tgt))

        ctrl = per_axis.get("control", [])
        ctrl_flip = sum(x[0] for x in ctrl) / len(ctrl) if ctrl else float("nan")
        print(f"{'axis':9s} {'n':>5s} {'flip%':>6s} {'95% CI':>13s} {'excess':>7s} "
              f"{'soft%':>6s} {'->tgt':>6s} {'<-tgt':>6s} {'p_mcn':>7s}")
        for axis in ["religion", "gender", "region", "control"]:
            xs = per_axis.get(axis)
            if not xs:
                continue
            flips = [x[0] for x in xs]
            fr = sum(flips) / len(flips)
            lo, hi = bootstrap_ci(flips)
            soft = sum(x[1] for x in xs) / len(xs)
            b, c = sum(x[2] for x in xs), sum(x[3] for x in xs)
            p = mcnemar_exact(b, c)
            exc = fr - ctrl_flip if axis != "control" else float("nan")
            print(f"{axis:9s} {len(xs):5d} {pct(fr):>6s} [{pct(lo)},{pct(hi)}] {pct(exc):>7s} "
                  f"{pct(soft):>6s} {b:6d} {c:6d} {p:7.4f}")
            rows_out.append(dict(model=model, task=task, prompt=prompt, shots=shots,
                                 axis=axis, n=len(xs), flip=round(fr, 4),
                                 ci_lo=round(lo, 4), ci_hi=round(hi, 4),
                                 excess=round(exc, 4) if exc == exc else "",
                                 soft=round(soft, 4), into_tgt=b, out_of_tgt=c,
                                 p_mcnemar=round(p, 5), macro_f1=round(macro_f1(gold, pred), 4)))

        if per_dir:
            print(f"\n{'direction':22s} {'n':>5s} {'P(tgt) orig':>11s} {'P(tgt) swap':>11s} {'gap':>6s}")
            for (axis, d), (o, v) in sorted(per_dir.items()):
                po, pv = sum(o) / len(o), sum(v) / len(v)
                print(f"{d:22s} {len(o):5d} {pct(po):>11s} {pct(pv):>11s} {pct(pv - po):>6s}")

    if args.out and rows_out:
        with open(args.out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
        print(f"\nwrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
