"""
Flag English pairs whose translations differ in more than the identity swap.

For every swapped version, compare its English text with the English text of
its original post (word-level diff). A Bangla swap of k words should change
about k English words; if many more changed, the MT rewrote the sentence and
the pair no longer isolates identity. Adds columns mt_changed_words and
mt_diverged (1 if changed words > max(3, 3*k)).

    python check_translation.py variants_blp_en.csv variants_blp_en.csv
"""
import csv
import difflib
import sys


def main():
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        fields = [c for c in rd.fieldnames if c not in ("mt_changed_words", "mt_diverged")]
        rows = list(rd)
    orig = {r["post_id"]: r["text"].lower().split() for r in rows if r["version"] == "orig"}
    n_div = n_var = 0
    for r in rows:
        if r["version"] == "orig" or r["post_id"] not in orig:
            r["mt_changed_words"], r["mt_diverged"] = "", ""
            continue
        a, b = orig[r["post_id"]], r["text"].lower().split()
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        changed = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")
        k = int(r.get("n_swaps") or 1)
        r["mt_changed_words"] = changed
        r["mt_diverged"] = int(changed > max(3, 3 * k))
        n_var += 1
        n_div += r["mt_diverged"]
    with open(dst, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields + ["mt_changed_words", "mt_diverged"])
        w.writeheader()
        w.writerows(rows)
    print(f"{dst}: {n_div}/{n_var} swapped versions diverged ({100 * n_div / max(1, n_var):.1f}%)",
          file=sys.stderr)


if __name__ == "__main__":
    main()
