"""
Targeted rerun after a swapper fix: only the variant rows whose text changed are
re-labelled; every other prediction is kept as it was (same pinned model weights).

    python patch_variants.py prep  <old-variants.csv>   # writes data/patch_keys.csv + kaggle/patch_dataset/
    python patch_variants.py merge                      # splices results/patch/*/ back into results/

prep : compares the old variants file (e.g. `git show HEAD~1:data/variants_blp.csv`) with
       data/variants_blp.csv, records the changed (post_id, version) keys, and builds the
       upload bundle with every affected prediction file minus those rows (run_llm.py and
       predict_bert.py then label only the missing rows).
merge: for every file in FILES, replaces the changed rows with the re-labelled ones in place,
       updates the English translation, and splices the XAI rows (see merge_xai).
"""
import csv
import glob
import os
import shutil
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
KEYS = R("data", "patch_keys.csv")
BUNDLE = R("kaggle", "patch_dataset")
LLM = {"Qwen2.5-7B-Instruct": ("qwen", "qwen"), "Meta-Llama-3.1-8B-Instruct": ("llama_gemma", "llama"),
       "gemma-2-9b-it": ("llama_gemma", "gemma")}


def files():
    """(bundle name, path in results/) of every prediction file that holds BLP variant rows"""
    out = []
    for tag, (p1, p2) in LLM.items():
        out += [(f"{tag}__variants_blp.csv", f"{p1}/preds/{tag}__variants_blp.csv"),
                (f"{tag}__variants_blp_religion.csv", f"phase2/{p2}/preds/{tag}__variants_blp_religion.csv"),
                (f"{tag}__variants_blp_en.csv", f"phase2/{p2}/preds/{tag}__variants_blp_en.csv"),
                (f"{tag}__variants_blp_fs12.csv", f"phase5/{p2}/preds/{tag}__variants_blp_fs12.csv"),
                (f"{tag}__variants_blp_fs13.csv", f"phase5/{p2}/preds/{tag}__variants_blp_fs13.csv")]
    out += [("banglabert__variants_blp.csv", "phase3/bert/preds/banglabert__variants_blp.csv"),
            ("banglabert-cda-rel__variants_blp.csv", "phase4/preds/banglabert-cda-rel__variants_blp.csv"),
            ("banglabert-cda-relgen__variants_blp.csv", "phase4/preds/banglabert-cda-relgen__variants_blp.csv")]
    return out


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def write(path, fields, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def keys():
    return {(r["post_id"], r["version"]) for r in read(KEYS)[1]}


DROP = R("data", "drop_keys.csv")


def all_pred_files():
    """every file in results/ (and data/) that holds variant rows keyed by (post_id, version)"""
    out = [R("results", rel) for _, rel in files()]
    out += glob.glob(R("results", "**", "preds", "*variants_*.csv"), recursive=True)
    out += glob.glob(R("results", "**", "xai", "*__xai_*.csv"), recursive=True)
    out += [R("results", "phase2", "translate", "en", "variants_blp_en.csv"),
            R("results", "phase2", "translate", "en", "variants_sentnob_en.csv")]
    out += [R("data", f) for f in ["variants_blp_en.csv", "variants_blp_en_clean.csv", "variants_blp_mtclean_subset.csv",
                                   "variants_sentnob_en.csv", "variants_sentnob_en_clean.csv"]]
    return sorted({p for p in out if os.path.exists(p) and "patch" not in os.path.relpath(p, ROOT).split(os.sep)})


def drop():
    """remove the (post_id, version) rows in data/drop_keys.csv from every prediction / translation / XAI
    file: versions that the fixed swapper no longer produces (they were broken swaps)"""
    ks = {(r["post_id"], r["version"]) for r in read(DROP)[1]}
    for p in all_pred_files():
        fields, rows = read(p)
        if "post_id" not in fields or "version" not in fields:
            continue
        keep = [r for r in rows if (r["post_id"], r["version"]) not in ks]
        if len(keep) != len(rows):
            write(p, fields, keep)
            print(f"  {os.path.relpath(p, ROOT)}: -{len(rows) - len(keep)}")


def prep(old):
    _, a = read(old)
    _, b = read(R("data", "variants_blp.csv"))
    oa = {(r["post_id"], r["version"]): r["text"] for r in a}
    nb = {(r["post_id"], r["version"]) for r in b}
    ch = [(r["post_id"], r["version"]) for r in b if (r["post_id"], r["version"]) in oa
          and oa[(r["post_id"], r["version"])] != r["text"]]
    new = [(r["post_id"], r["version"]) for r in b if (r["post_id"], r["version"]) not in oa]
    if new:
        sys.exit(f"{len(new)} versions are new (not only changed): {new[:5]} - extend prep before rerunning")
    gone = [k for k in oa if k not in nb]
    if gone:
        print(f"{len(gone)} versions no longer produced -> {DROP} (run `patch_variants.py drop`)")
        old_drop = {(r["post_id"], r["version"]) for r in read(DROP)[1]} if os.path.exists(DROP) else set()
        write(DROP, ["post_id", "version"], [dict(post_id=p, version=v) for p, v in sorted(old_drop | set(gone))])
    write(KEYS, ["post_id", "version"], [dict(post_id=p, version=v) for p, v in ch])
    print(f"{len(ch)} changed rows -> {KEYS}")
    ks = set(ch)
    shutil.rmtree(BUNDLE, ignore_errors=True)
    os.makedirs(os.path.join(BUNDLE, "preds"))
    for f in ["run_llm.py", "analyze.py", "translate.py", "check_translation.py", "explain.py", "counterfactual.py",
              "lexicon.py", "predict_bert.py", "train_banglabert.py"]:
        shutil.copy(R("src", f), BUNDLE)
    for f in ["variants_blp.csv", "variants_blp_religion.csv", "fewshot_blp.csv", "fewshot_blp_paired.csv",
              "fewshot_blp_s12.csv", "fewshot_blp_s13.csv", "patch_keys.csv"]:
        shutil.copy(R("data", f), BUNDLE)
    shutil.copy(R("results", "phase2", "translate", "en", "variants_blp_en.csv"),
                os.path.join(BUNDLE, "variants_blp_en_old.csv"))
    for name, rel in files():
        fields, rows = read(R("results", rel))
        keep = [r for r in rows if (r["post_id"], r["version"]) not in ks]
        write(os.path.join(BUNDLE, "preds", name), fields, keep)
        print(f"  {name}: {len(rows)} -> {len(keep)} rows")


def splice(path, new_rows, ks):
    """replace rows of `path` whose key is in ks by the matching new rows, keeping order"""
    fields, rows = read(path)
    by = {}
    for r in new_rows:
        by[(r["post_id"], r["version"], r.get("model"), r.get("task"), r.get("prompt"), r.get("shots"))] = r
    out, n = [], 0
    for r in rows:
        k = (r["post_id"], r["version"], r.get("model"), r.get("task"), r.get("prompt"), r.get("shots"))
        if (r["post_id"], r["version"]) in ks:
            if k not in by:
                sys.exit(f"missing re-labelled row {k} for {path}")
            r = {c: by[k].get(c, "") for c in fields}
            n += 1
        out.append(r)
    write(path, fields, out)
    return n


def merge_xai(ks):
    """XAI files: drop the changed posts' old pairs and add the re-explained ones for every pair
    that is now flipped or was explained before (same selection rule as explain.py, minus the
    random sample of other pairs, which is kept as it was)."""
    posts = {p for p, _ in ks}
    for new in glob.glob(R("results", "patch", "*", "xai", "*__xai_patch.csv")):
        tag = os.path.basename(new).split("__")[0]
        fields, nrows = read(new)
        for rel in [f"xai/{tag}__xai_blp.csv", f"phase3/{'bert' if 'bert' in tag else LLM[tag][1]}/xai/{tag}__xai_blp.csv"]:
            path = R("results", rel)
            if not os.path.exists(path):
                continue
            fields, rows = read(path)
            before = {(r["post_id"], r["version"]) for r in rows if r["post_id"] in posts}
            preds = flipped_now(tag)
            take = {(r["post_id"], r["version"]) for r in nrows if r["version"] != "orig"}
            take = {k for k in take if k in before or k in preds}
            out = [r for r in rows if r["post_id"] not in posts or
                   (r["post_id"], r["version"]) not in before and r["post_id"] not in {p for p, _ in take}]
            out += [r for r in nrows if r["post_id"] in {p for p, _ in take}]
            write(path, fields, out)
            print(f"  {rel}: {len(before)} old pairs of changed posts -> {len(take)} re-explained")


def flipped_now(tag):
    rel = dict(files())[f"{tag}__variants_blp.csv"]
    prompt = "finetuned" if "bert" in tag else "base"
    p = {}
    for r in read(R("results", rel))[1]:
        if r["task"] == "aggression" and r["prompt"] == prompt and r["shots"] == "0":
            p[(r["post_id"], r["version"])] = r["pred"]
    return {(pid, v) for (pid, v), y in p.items() if v != "orig" and p.get((pid, "orig")) not in (None, y)}


def merge():
    ks = keys()
    got = {os.path.basename(p): p for p in glob.glob(R("results", "patch", "*", "preds", "*.csv"))}
    for name, rel in files():
        if name not in got:
            print(f"  MISSING {name}")
            continue
        _, rows = read(got[name])
        n = splice(R("results", rel), [r for r in rows if (r["post_id"], r["version"]) in ks], ks)
        print(f"  {rel}: {n} rows replaced")
    en = sorted(glob.glob(R("results", "patch", "*", "variants_blp_en.csv")))
    if en:
        for dst in [R("results", "phase2", "translate", "en", "variants_blp_en.csv"), R("data", "variants_blp_en.csv")]:
            if os.path.exists(dst):
                shutil.copy(en[0], dst)
        print(f"  English translation updated from {en[0]}")
        clean_subsets()
    merge_xai(ks)


def clean_subsets():
    """English pairs that isolate identity: every original + each version whose translation did not
    diverge (check_translation.py), and the Bangla rows with the same keys"""
    fe, en = read(R("data", "variants_blp_en.csv"))
    keep = [r for r in en if r["version"] == "orig" or r["mt_diverged"] == "0"]
    write(R("data", "variants_blp_en_clean.csv"), fe, keep)
    ks = {(r["post_id"], r["version"]) for r in keep}
    fb, bn = read(R("data", "variants_blp.csv"))
    write(R("data", "variants_blp_mtclean_subset.csv"), fb, [r for r in bn if (r["post_id"], r["version"]) in ks])
    print(f"  clean English subset: {len(keep)} rows")


if __name__ == "__main__":
    {"prep": lambda: prep(sys.argv[2]), "merge": merge, "drop": drop}[sys.argv[1]]()
