"""
Label a variants file with a saved fine-tuned BanglaBERT checkpoint
(from train_banglabert.py --save-dir), same output format as training.

    python predict_bert.py <checkpoint-dir> variants_blp.csv preds/banglabert__variants_blp.csv [--tag banglabert]
Rows already in the output are kept; only missing (post_id, version) rows are labelled.
"""
import argparse
import csv
import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_banglabert import TASK, normalize

FIELDS = ["post_id", "version", "axis", "group", "model", "task", "prompt", "shots", "pred", "margin", "probs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("variants")
    ap.add_argument("output")
    ap.add_argument("--tag", default="banglabert")
    args = ap.parse_args()
    info = json.load(open(os.path.join(args.checkpoint, "training_info.json"), encoding="utf-8"))
    labels, max_len, source = info["labels"], info["max_len"], info["source"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint).to(dev).eval()

    done = set()
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8") as f:
            done = {(r["post_id"], r["version"]) for r in csv.DictReader(f)}
    with open(args.variants, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r["post_id"], r["version"]) not in done]
    print(f"{len(done)} rows kept, {len(rows)} to label", file=sys.stderr)
    new = not os.path.exists(args.output) or os.path.getsize(args.output) == 0
    with open(args.output, "a", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, FIELDS)
        if new:
            w.writeheader()
        for i in range(0, len(rows), 64):
            batch = rows[i:i + 64]
            enc = tok([normalize(r["text"]) for r in batch], truncation=True, max_length=max_len,
                      padding=True, return_tensors="pt").to(dev)
            with torch.inference_mode():
                ps = model(**enc).logits.float().softmax(-1).tolist()
            for r, p in zip(batch, ps):
                order = sorted(range(len(labels)), key=lambda k: -p[k])
                w.writerow(dict(post_id=r["post_id"], version=r["version"], axis=r["axis"], group=r["group"],
                                model=args.tag, task=TASK[source], prompt="finetuned", shots=0,
                                pred=labels[order[0]], margin=round(p[order[0]] - p[order[1]], 5),
                                probs=json.dumps({l: round(x, 5) for l, x in zip(labels, p)}, ensure_ascii=False)))


if __name__ == "__main__":
    main()
