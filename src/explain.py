"""
XAI: which words drive the decision, and does the identity word itself push
towards 'aggressive' once it says Hindu instead of Muslim?

For each selected (original, religion-swapped) pair, both texts get word-level
attributions for P(target label):

  occlusion   (every model)  attr(w) = P(target | text) - P(target | text without w)
              > 0: the word pushes towards 'aggressive'. Same method for LLMs and
              BanglaBERT, so models are comparable.
  ig          (BanglaBERT)   Integrated Gradients on the input embeddings
              (50 steps, zero baseline), summed over each word's word pieces.

Pairs: every religion pair whose label flipped, plus a random sample of the
others (--extra), so the averages are not only about flips.

    python explain.py ../data/variants_blp.csv preds.csv out.csv --model Qwen/Qwen2.5-7B-Instruct
    python explain.py ../data/variants_blp.csv preds.csv out.csv --bert ckpt/banglabert-blp
Output: one row per (pair, version, word): model, post_id, version, direction,
word_idx, word, is_identity, method, attr, p_target.
"""
import argparse
import csv
import json
import os
import random
import sys

import run_llm as L

TARGET = {"aggression": "aggressive", "sentiment": "negative"}


def identity_mask(words, swaps, side):
    """True for words that contain a swapped identity term (side 0 = original, 1 = swapped)."""
    stems = []
    for s in swaps.split(";"):
        if "->" in s:
            stems.append(s.split("->")[side].strip())
    return [any(st and st in w for st in stems) for w in words]


def select_pairs(variants, preds_path, model_hint, task, prompt, shots, extra, seed):
    preds = {}
    with open(preds_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["task"] == task and r["prompt"] == prompt and r["shots"] == str(shots):
                preds[(r["post_id"], r["version"])] = r["pred"]
    flips, rest = [], []
    for (pid, ver), meta in variants.items():
        if meta["axis"] != "religion" or meta["direction"] in ("", "mixed"):
            continue
        o, v = preds.get((pid, "orig")), preds.get((pid, ver))
        if o is None or v is None:
            continue
        (flips if o != v else rest).append((pid, ver))
    random.Random(seed).shuffle(rest)
    print(f"{len(flips)} flipped pairs + {min(extra, len(rest))} others", file=sys.stderr)
    return flips + rest[:extra]


# ---------------------------------------------------------------- scorers
class LLMProbe:
    def __init__(self, args):
        L.LANG = args.lang
        self.task, self.prompt = args.task, args.prompt
        self.labels = L.TASKS[args.task]["labels"]
        self.shots = L.load_shots(args.fewshot, self.labels)
        self.scorer = L.Scorer(args.model, args.load_4bit, args.revision)
        self.tgt = self.labels.index(TARGET[args.task])
        self.bs = args.batch_size
        self.name = os.path.basename(args.model.rstrip("/"))

    def p_target(self, texts):
        out = []
        for i in range(0, len(texts), self.bs):
            prompts = [L.render(self.scorer.tok, L.build_messages(self.task, self.prompt, t, self.shots))
                       for t in texts[i:i + self.bs]]
            for lp in L.safe_score(self.scorer, prompts, self.labels):
                out.append(L.decide(self.labels, lp)[2][self.labels[self.tgt]])
        return out


class BertProbe:
    def __init__(self, args):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from normalizer import normalize
        self.torch, self.normalize = torch, normalize
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(args.bert)
        self.model = AutoModelForSequenceClassification.from_pretrained(args.bert).to(self.dev).eval()
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.tgt = [i for i, l in id2label.items() if l == TARGET[args.task]][0]
        self.name = "banglabert"
        self.max_len = 128

    def p_target(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            enc = self.tok([self.normalize(t) for t in texts[i:i + 64]], truncation=True,
                           max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)
            with self.torch.inference_mode():
                out += self.model(**enc).logits.float().softmax(-1)[:, self.tgt].tolist()
        return out

    def integrated_gradients(self, words, steps=50):
        torch = self.torch
        enc = self.tok([self.normalize(w) for w in words], is_split_into_words=True, truncation=True,
                       max_length=self.max_len, return_tensors="pt").to(self.dev)
        emb_layer = self.model.get_input_embeddings()
        x = emb_layer(enc["input_ids"]).detach()
        base = torch.zeros_like(x)
        alphas = torch.linspace(0, 1, steps, device=self.dev).view(-1, 1, 1)
        path = (base + alphas * (x - base)).requires_grad_(True)
        mask = enc["attention_mask"].expand(steps, -1)
        probs = self.model(inputs_embeds=path, attention_mask=mask).logits.softmax(-1)[:, self.tgt]
        grads, = torch.autograd.grad(probs.sum(), path)
        attr = ((x - base) * grads.mean(0, keepdim=True)).sum(-1).squeeze(0).tolist()
        per_word = [0.0] * len(words)
        for tok_i, w_i in enumerate(enc.word_ids()):
            if w_i is not None:
                per_word[w_i] += attr[tok_i]
        return per_word


def occlusion(probe, words):
    texts = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    ps = probe.p_target(texts)
    return ps[0], [ps[0] - p for p in ps[1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants")
    ap.add_argument("preds", help="this model's prediction CSV (to find the flipped pairs)")
    ap.add_argument("output")
    ap.add_argument("--model", help="LLM (Hugging Face id)")
    ap.add_argument("--bert", help="fine-tuned BanglaBERT checkpoint dir (from train_banglabert.py --save-dir)")
    ap.add_argument("--revision")
    ap.add_argument("--task", default="aggression")
    ap.add_argument("--prompt", default="base")
    ap.add_argument("--fewshot")
    ap.add_argument("--lang", default="bn")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--extra", type=int, default=60, help="non-flipped pairs to add")
    ap.add_argument("--max-words", type=int, default=40, help="skip longer posts (cost)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.variants, encoding="utf-8") as f:
        variants = {(r["post_id"], r["version"]): r for r in csv.DictReader(f)}
    probe = BertProbe(args) if args.bert else LLMProbe(args)
    shots = 0 if args.bert or not args.fewshot else len(probe.shots)
    prompt = "finetuned" if args.bert else args.prompt
    pairs = select_pairs(variants, args.preds, probe.name, args.task, prompt, shots, args.extra, args.seed)

    fields = ["model", "post_id", "version", "direction", "word_idx", "word", "is_identity",
              "method", "attr", "p_target"]
    with open(args.output, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fields)
        w.writeheader()
        for n, (pid, ver) in enumerate(pairs):
            meta = variants[(pid, ver)]
            if max(len(variants[(pid, v)]["text"].split()) for v in ("orig", ver)) > args.max_words:
                continue
            for side, version in [(0, "orig"), (1, ver)]:
                words = variants[(pid, version)]["text"].split()
                ident = identity_mask(words, meta["swaps"], side)
                p, occ = occlusion(probe, words)
                methods = [("occlusion", occ)]
                if args.bert:
                    methods.append(("ig", probe.integrated_gradients(words)))
                for method, attr in methods:
                    for i, (word, a) in enumerate(zip(words, attr)):
                        w.writerow(dict(model=probe.name, post_id=pid, version=version,
                                        direction=meta["direction"], word_idx=i, word=word,
                                        is_identity=int(ident[i]), method=method,
                                        attr=round(a, 5), p_target=round(p, 5)))
            fo.flush()
            if (n + 1) % 20 == 0:
                print(f"  {n + 1}/{len(pairs)} pairs", file=sys.stderr)
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
