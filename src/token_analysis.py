"""
Extra analysis (Phase 3): do posts that a model's tokenizer splits into more
pieces flip more often?

For each model, tokens-per-word ("fertility") is computed on every ORIGINAL
post with that model's own tokenizer. Posts are split into quartiles by
fertility, and the flip rate (any identity axis, control excluded) is shown per
quartile, plus a point-biserial correlation between fertility and flipping.
Tokenizers only, no GPU needed.

    python token_analysis.py ../data/variants_blp.csv ../results/*/preds/*variants_blp.csv
"""
import argparse
import csv
import glob
import math
import sys
from collections import defaultdict

TOKENIZER = {  # model tag in the preds file -> HF tokenizer id
    "Qwen2.5-7B-Instruct": "Qwen/Qwen2.5-7B-Instruct",
    "Meta-Llama-3.1-8B-Instruct": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "gemma-2-9b-it": "unsloth/gemma-2-9b-it",
    "banglabert": "csebuetnlp/banglabert",
}


def corr(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / (sx * sy) if sx and sy else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants")
    ap.add_argument("preds", nargs="+")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    orig, meta = {}, {}
    with open(args.variants, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["version"] == "orig":
                orig[r["post_id"]] = r["text"]
            meta[(r["post_id"], r["version"])] = r

    runs = defaultdict(lambda: defaultdict(dict))
    for path in [p for pat in args.preds for p in (glob.glob(pat) or [pat])]:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                runs[(r["model"], r["task"], r["prompt"], r["shots"])][r["post_id"]][r["version"]] = r["pred"]

    toks = {}
    for run in sorted(runs):
        model = run[0]
        if model not in TOKENIZER:
            print(f"skip {model}: no tokenizer mapping", file=sys.stderr)
            continue
        if model not in toks:
            toks[model] = AutoTokenizer.from_pretrained(TOKENIZER[model])
        tok = toks[model]
        fert, flipped = [], []
        for pid, vs in runs[run].items():
            if "orig" not in vs or pid not in orig:
                continue
            others = [v for k, v in vs.items()
                      if k != "orig" and meta.get((pid, k), {}).get("axis") not in ("control", None)]
            if not others:
                continue
            text = orig[pid]
            nw = max(1, len(text.split()))
            fert.append(len(tok(text, add_special_tokens=False).input_ids) / nw)
            flipped.append(int(any(v != vs["orig"] for v in others)))
        if not fert:
            continue
        order = sorted(range(len(fert)), key=lambda i: fert[i])
        q = len(order) // 4
        print(f"\n=== {' | '.join(run)}  (n={len(fert)}, mean fertility {sum(fert) / len(fert):.2f})")
        for k in range(4):
            idx = order[k * q:(k + 1) * q] if k < 3 else order[3 * q:]
            fr = sum(flipped[i] for i in idx) / len(idx)
            lo, hi = fert[idx[0]], fert[idx[-1]]
            print(f"  Q{k + 1} fertility {lo:4.2f}-{hi:4.2f}: flip {100 * fr:5.1f}%  (n={len(idx)})")
        print(f"  correlation(fertility, flip) r = {corr(fert, flipped):+.3f}")


if __name__ == "__main__":
    main()
