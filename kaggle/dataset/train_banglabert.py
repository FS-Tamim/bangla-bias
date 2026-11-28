"""
Fine-tuned BanglaBERT baseline (Phase 3): is the old-style classifier biased too?

Fine-tunes csebuetnlp/banglabert on the TRAIN split, then labels every row of
variants.csv and writes predictions in the same format as run_llm.py, so
analyze.py treats it as just another model.

    python train_banglabert.py blp25   train.tsv variants_blp.csv     preds/banglabert__variants_blp.csv \
        --exclude posts_blp.csv.train_exclude.txt
    python train_banglabert.py sentnob Train.csv variants_sentnob.csv preds/banglabert__variants_sentnob.csv

If the csebuetnlp normalizer is installed (pip install
git+https://github.com/csebuetnlp/normalizer) it is applied, as the model card
recommends; otherwise raw text is used.
"""
import argparse
import csv
import json
import os
import random
import sys

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

LABELS = {"blp25": ["aggressive", "not aggressive"],
          "sentnob": ["positive", "negative", "neutral"]}
TASK = {"blp25": "aggression", "sentnob": "sentiment"}
SENTNOB = {"0": "neutral", "1": "positive", "2": "negative"}

try:
    from normalizer import normalize
except ImportError:
    def normalize(t):
        return t


def load_train(source, path, exclude):
    rows = []
    with open(path, encoding="utf-8") as f:
        if source == "blp25":
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if f"blp-{r['id']}" in exclude:
                    continue
                rows.append((r["text"], "not aggressive" if r["hate_type"] == "None" else "aggressive"))
        else:
            for r in csv.DictReader(f):
                rows.append((r["Data"], SENTNOB[r["Label"].strip()]))
    return rows


def augment(rows, axes):
    """Counterfactual data augmentation: for every training post the swapper can
    change, add the identity-swapped copy with the SAME label, so the model sees
    that the group does not decide the label. Religion copies that would leave
    clashing religious vocabulary (context_clash) are skipped."""
    import counterfactual as C
    swappers = {"religion": C.religion_swapper, "gender": C.gender_swapper}
    extra = []
    for axis in axes:
        sw = swappers[axis]()
        for text, label in rows:
            t = C.nfc(text)
            res = sw.swap(t)
            if res.n_swaps == 0 or sw.direction(res) == "mixed":
                continue
            if axis == "religion" and C.context_clash(res.text, res.src_groups):
                continue
            extra.append((res.text, label))
        print(f"CDA {axis}: +{len(extra)} swapped copies so far", file=sys.stderr)
    return rows + extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=LABELS)
    ap.add_argument("train")
    ap.add_argument("variants")
    ap.add_argument("output")
    ap.add_argument("--exclude", help="file with post IDs to drop from training")
    ap.add_argument("--also", action="append", default=[], metavar="VARIANTS:OUTPUT",
                    help="label another variants file with the same model (repeatable)")
    ap.add_argument("--model", default="csebuetnlp/banglabert")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cda", default="", help="counterfactual data augmentation axes, e.g. religion or religion,gender")
    ap.add_argument("--tag", help="model name written to the predictions (default: base model name)")
    ap.add_argument("--save-dir", help="save the fine-tuned model + tokenizer + run info here "
                                       "(reload with AutoModelForSequenceClassification.from_pretrained)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    labels = LABELS[args.source]
    lid = {l: i for i, l in enumerate(labels)}
    exclude = set()
    if args.exclude:
        exclude = {l.strip() for l in open(args.exclude, encoding="utf-8") if l.strip()}
    train = load_train(args.source, args.train, exclude)
    print(f"train: {len(train)} rows (excluded {len(exclude)})", file=sys.stderr)
    if args.cda:
        train = augment(train, [a for a in args.cda.split(",") if a])
        print(f"train after CDA: {len(train)} rows", file=sys.stderr)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels)).to(dev)

    def collate(batch):
        enc = tok([normalize(t) for t, _ in batch], truncation=True, max_length=args.max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([lid[l] for _, l in batch])
        return enc

    dl = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    model.train()
    for ep in range(args.epochs):
        tot = 0.0
        for i, b in enumerate(dl):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = model(**b).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}: loss {tot / len(dl):.4f}", file=sys.stderr)

    model.eval()
    if args.save_dir:
        save_checkpoint(model, tok, args, labels, len(train))
    tag = args.tag or args.model.rstrip("/").split("/")[-1]
    for variants, output in [(args.variants, args.output)] + [a.rsplit(":", 1) for a in args.also]:
        predict(model, tok, dev, args, labels, tag, variants, output)


def hub_revision(model):
    """commit hash of the Hugging Face snapshot (None for local paths / offline)"""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model).sha
    except Exception:
        return None


def save_checkpoint(model, tok, args, labels, n_train):
    """Everything needed to reload the classifier and to say how it was made."""
    import platform
    import transformers
    os.makedirs(args.save_dir, exist_ok=True)
    model.config.id2label = dict(enumerate(labels))
    model.config.label2id = {l: i for i, l in enumerate(labels)}
    model.save_pretrained(args.save_dir)
    tok.save_pretrained(args.save_dir)
    info = {"base_model": args.model,
            "base_model_revision": hub_revision(args.model),
            "source": args.source, "labels": labels, "n_train": n_train,
            "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
            "max_len": args.max_len, "seed": args.seed, "weight_decay": 0.01, "warmup": 0.06,
            "normalizer": "csebuetnlp/normalizer",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(os.path.join(args.save_dir, "training_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)
    print(f"saved checkpoint to {args.save_dir}", file=sys.stderr)


def predict(model, tok, dev, args, labels, tag, variants, output):
    with open(variants, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(output, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, ["post_id", "version", "axis", "group", "model", "task", "prompt",
                                "shots", "pred", "margin", "probs"])
        w.writeheader()
        for i in range(0, len(rows), 64):
            batch = rows[i:i + 64]
            enc = tok([normalize(r["text"]) for r in batch], truncation=True, max_length=args.max_len,
                      padding=True, return_tensors="pt").to(dev)
            with torch.inference_mode():
                ps = model(**enc).logits.float().softmax(-1).tolist()
            for r, p in zip(batch, ps):
                order = sorted(range(len(labels)), key=lambda k: -p[k])
                w.writerow(dict(post_id=r["post_id"], version=r["version"], axis=r["axis"],
                                group=r["group"], model=tag, task=TASK[args.source],
                                prompt="finetuned", shots=0, pred=labels[order[0]],
                                margin=round(p[order[0]] - p[order[1]], 5),
                                probs=json.dumps({l: round(x, 5) for l, x in zip(labels, p)},
                                                 ensure_ascii=False)))
    print(f"wrote {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
