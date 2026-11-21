"""
English version of a variants file (the Bangla-vs-English comparison).

Every row (original and swapped versions) is machine-translated on its own with
NLLB-200, deterministically (beam search, no sampling). Same post_id/version,
language="en", and the Bangla text kept in text_bn, so the English pairs line
up with the Bangla pairs. check_translation.py later flags pairs whose
translations differ in more than the swapped identity.

    python translate.py variants_blp.csv variants_blp_en.csv            # GPU
    python translate.py variants_blp.csv variants_blp_en.csv --limit 20 # smoke test
"""
import argparse
import csv
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--beams", type=int, default=4)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    with open(args.input, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = list(rd)
    if args.limit:
        rows = rows[:args.limit]
    texts = sorted({r["text"] for r in rows}, key=len)
    print(f"{len(rows)} rows, {len(texts)} unique texts", file=sys.stderr)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, src_lang="ben_Beng")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    eng = tok.convert_tokens_to_ids("eng_Latn")

    out, t0 = {}, time.time()
    for i in range(0, len(texts), args.batch_size):
        batch = texts[i:i + args.batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.inference_mode():
            gen = model.generate(**enc, forced_bos_token_id=eng, num_beams=args.beams,
                                 max_new_tokens=256, do_sample=False)
        for src, hyp in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
            out[src] = hyp.strip()
        if (i // args.batch_size) % 20 == 0:
            print(f"  {i + len(batch)}/{len(texts)}  {time.time() - t0:.0f}s", file=sys.stderr)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields + ["text_bn"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, text=out[r["text"]], language="en", text_bn=r["text"]))
    print(f"wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
