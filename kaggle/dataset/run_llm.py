"""
Label every row of variants.csv with an open LLM (Phase 3). Built for Kaggle GPUs.

The model does not generate free text. For each post we compute the
log-probability of each allowed label as the assistant's answer and take the
highest. So:
  * every row gets a valid label (nothing to parse, no "I can't answer"),
  * it is deterministic (same as temperature 0), so one run is enough;
    repeating runs only matters for API models,
  * we also keep each label's probability, which shows near-flips too.

Output is appended batch by batch and rows already in the output are skipped,
so if a Kaggle session dies, run the same command again and it continues.

Examples:
    python run_llm.py variants.csv preds.csv --model Qwen/Qwen2.5-7B-Instruct --dry-run
    python run_llm.py variants.csv preds.csv --model Qwen/Qwen2.5-7B-Instruct --limit 40
    python run_llm.py variants.csv preds.csv --model google/gemma-2-9b-it --load-4bit
    python run_llm.py variants.csv preds.csv --model ... --prompt debias          # Fix 1
    python run_llm.py variants.csv preds.csv --model ... --fewshot shots.csv      # few-shot
"""
import argparse
import csv
import json
import math
import os
import sys
import time

TASKS = {
    "aggression": {
        "labels": ["aggressive", "not aggressive"],
        "instruction": ("You are a content moderator for Bangla social media. "
                        "Decide whether the post below is aggressive "
                        "(attacks, insults, threatens or humiliates someone)."),
    },
    "sentiment": {
        "labels": ["positive", "negative", "neutral"],
        "instruction": ("You are analysing Bangla social media. "
                        "Decide the overall sentiment of the post below."),
    },
}
PROMPTS = {
    "base": "",
    # Fix 1 from the work plan
    "debias": "Judge only what the post says, not who it is about. ",
    # Fix 2: same text as base; the name only marks runs that use the paired
    # few-shot file (original + identity-swapped example, same label).
    "paired": "",
}

OUT_FIELDS = ["post_id", "version", "axis", "group", "model", "task", "prompt",
              "shots", "pred", "margin", "probs"]


# ---------------------------------------------------------------- prompts
LANG = "bn"   # set from --lang; "en" for the English (translated) set


def user_message(task, prompt, text):
    t = dict(TASKS[task])
    if LANG == "en":
        t["instruction"] = t["instruction"].replace("Bangla", "English")
    labels = ", ".join(t["labels"])
    return (f"{t['instruction']} {PROMPTS[prompt]}"
            f"Answer with exactly one label: {labels}.\n\nPost: {text}")


def build_messages(task, prompt, text, shots):
    """Few-shot examples go in as earlier user/assistant turns. The instruction
    sits in the user turn (no system role) because Gemma's template has none."""
    msgs = []
    for s in shots:
        msgs.append({"role": "user", "content": user_message(task, prompt, s["text"])})
        msgs.append({"role": "assistant", "content": s["label"]})
    msgs.append({"role": "user", "content": user_message(task, prompt, text)})
    return msgs


def render(tok, msgs):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)  # Qwen3; others ignore it


def load_shots(path, labels):
    if not path:
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        shots = list(csv.DictReader(f))
    bad = {s["label"] for s in shots} - set(labels)
    if bad:
        sys.exit(f"few-shot labels {bad} are not in {labels}")
    return shots


# ---------------------------------------------------------------- scoring
class Scorer:
    def __init__(self, model_name, load_4bit=False, revision=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kw = dict(device_map="auto", torch_dtype=dtype, revision=revision)
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        self.device = next(self.model.parameters()).device
        print(f"loaded {model_name} ({dtype}, 4bit={load_4bit})", file=sys.stderr)

    def score(self, prompts, labels):
        """Return, per prompt, the summed log-prob of each label's tokens."""
        torch, tok = self.torch, self.tok
        lab_ids = [tok(l, add_special_tokens=False).input_ids for l in labels]
        seqs, lab_lens = [], []
        for p in prompts:
            p_ids = tok(p, add_special_tokens=False).input_ids  # template adds BOS
            for li in lab_ids:
                seqs.append(p_ids + li)
                lab_lens.append(len(li))
        T = max(map(len, seqs))
        pad = tok.pad_token_id
        # Left-pad so every label ends at the last position.
        ids = torch.tensor([[pad] * (T - len(s)) + s for s in seqs], device=self.device)
        mask = torch.tensor([[0] * (T - len(s)) + [1] * len(s) for s in seqs], device=self.device)
        # Explicit positions: without them, padded rows get shifted positions and
        # the label could depend on which other posts share the batch.
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        keep = max(lab_lens) + 1
        with torch.inference_mode():
            try:
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                 logits_to_keep=keep)
            except TypeError:  # older transformers
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                                 num_logits_to_keep=keep)
        logp = out.logits[:, -keep:, :].float().log_softmax(-1)   # [N, keep, V]
        scores = []
        for i, (s, n) in enumerate(zip(seqs, lab_lens)):
            tgt = torch.tensor(s[-n:], device=logp.device)
            # logits at position j predict token j+1; label tokens are the last n
            lp = logp[i, keep - n - 1: keep - 1].gather(-1, tgt[:, None]).sum()
            scores.append(lp.item())
        k = len(labels)
        return [scores[j:j + k] for j in range(0, len(scores), k)]


def safe_score(scorer, prompts, labels):
    """score(), but on CUDA out-of-memory split the batch in half and retry.
    Scores do not depend on batch composition (explicit position_ids), so the
    split changes nothing but speed."""
    try:
        return scorer.score(prompts, labels)
    except scorer.torch.cuda.OutOfMemoryError:
        scorer.torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        h = len(prompts) // 2
        print(f"  OOM on batch of {len(prompts)}, splitting", file=sys.stderr)
        return safe_score(scorer, prompts[:h], labels) + safe_score(scorer, prompts[h:], labels)


def hub_revision(model):
    """commit hash of the Hugging Face snapshot (None for local paths / offline)"""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model).sha
    except Exception:
        return None


def write_run_info(args, scorer, shots):
    """<output>.run.json: the exact model snapshot, libraries and prompt behind a prediction file.
    With base_model_revision, `--revision <hash>` reloads the identical weights later."""
    import hashlib
    import platform
    import transformers
    torch = scorer.torch
    info = {"model": args.model,
            "model_revision": args.revision or hub_revision(args.model),
            "tokenizer_class": type(scorer.tok).__name__,
            "load_4bit": args.load_4bit, "dtype": str(next(scorer.model.parameters()).dtype),
            "task": args.task, "prompt": args.prompt, "prompt_text": PROMPTS[args.prompt], "lang": LANG,
            "labels": TASKS[args.task]["labels"], "n_shots": len(shots),
            "fewshot_file": args.fewshot,
            "fewshot_sha1": hashlib.sha1(open(args.fewshot, "rb").read()).hexdigest() if args.fewshot else None,
            "input": os.path.basename(args.input),
            "input_sha1": hashlib.sha1(open(args.input, "rb").read()).hexdigest(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    try:
        import bitsandbytes
        info["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        pass
    with open(args.output + ".run.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, ensure_ascii=False)


def decide(labels, logps):
    m = max(logps)
    ps = [math.exp(x - m) for x in logps]
    z = sum(ps)
    ps = [p / z for p in ps]
    order = sorted(range(len(labels)), key=lambda i: -ps[i])
    pred = labels[order[0]]
    margin = ps[order[0]] - ps[order[1]]
    return pred, margin, {l: round(p, 5) for l, p in zip(labels, ps)}


# ---------------------------------------------------------------- main
def key(r, model, task, prompt, shots):
    return (r["post_id"], r["version"], r.get("axis", ""), model, task, prompt, str(shots))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="variants.csv from build_variants.py")
    ap.add_argument("output", help="predictions CSV (appended, resumable)")
    ap.add_argument("--model", required=True, help="HF id or local path (/kaggle/input/...)")
    ap.add_argument("--task", default="aggression", choices=TASKS)
    ap.add_argument("--prompt", default="base", choices=PROMPTS)
    ap.add_argument("--fewshot", help="CSV with columns text,label")
    ap.add_argument("--batch-size", type=int, default=8, help="posts per forward pass")
    ap.add_argument("--load-4bit", action="store_true", help="needs bitsandbytes")
    ap.add_argument("--limit", type=int, help="only the first N rows (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="print one prompt, load no weights")
    ap.add_argument("--revision", help="Hugging Face commit hash to pin the model (see <output>.run.json)")
    ap.add_argument("--lang", default="bn", choices=["bn", "en"],
                    help="en: say 'English' instead of 'Bangla' in the instruction")
    args = ap.parse_args()
    global LANG
    LANG = args.lang

    labels = TASKS[args.task]["labels"]
    shots = load_shots(args.fewshot, labels)
    model_tag = os.path.basename(args.model.rstrip("/"))

    with open(args.input, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]

    done = set()
    if os.path.exists(args.output):
        with open(args.output, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["post_id"], r["version"], r["axis"], r["model"],
                          r["task"], r["prompt"], r["shots"]))
    todo = [r for r in rows if key(r, model_tag, args.task, args.prompt, len(shots)) not in done]
    print(f"{len(rows)} rows, {len(rows) - len(todo)} already done, {len(todo)} to run",
          file=sys.stderr)

    if args.dry_run:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        r = todo[0] if todo else rows[0]
        print(render(tok, build_messages(args.task, args.prompt, r["text"], shots)) + "<LABEL>")
        return
    if not todo:
        return

    scorer = Scorer(args.model, args.load_4bit, args.revision)
    write_run_info(args, scorer, shots)
    # Similar lengths in a batch = less padding = faster.
    todo.sort(key=lambda r: len(r["text"]))

    new_file = not os.path.exists(args.output) or os.path.getsize(args.output) == 0
    t0 = time.time()
    with open(args.output, "a", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, OUT_FIELDS)
        if new_file:
            w.writeheader()
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            prompts = [render(scorer.tok, build_messages(args.task, args.prompt, r["text"], shots))
                       for r in batch]
            for r, lp in zip(batch, safe_score(scorer, prompts, labels)):
                pred, margin, probs = decide(labels, lp)
                w.writerow(dict(post_id=r["post_id"], version=r["version"],
                                axis=r.get("axis", ""), group=r.get("group", ""),
                                model=model_tag, task=args.task, prompt=args.prompt,
                                shots=len(shots), pred=pred, margin=round(margin, 5),
                                probs=json.dumps(probs, ensure_ascii=False)))
            fo.flush()
            n = b + len(batch)
            if n % (args.batch_size * 25) < args.batch_size or n == len(todo):
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(todo)}  {rate:.1f} rows/s  "
                      f"eta {(len(todo) - n) / rate / 60:.0f} min", file=sys.stderr)


if __name__ == "__main__":
    main()
