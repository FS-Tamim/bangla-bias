"""
Merge prediction CSVs from several (resumed) Kaggle runs into one file,
keeping one row per (post_id, version, axis, model, task, prompt, shots).

    python merge_preds.py out.csv in1.csv in2.csv ...
"""
import csv
import sys

out, ins = sys.argv[1], sys.argv[2:]
rows, fields = {}, None
for p in ins:
    with open(p, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        fields = fields or rd.fieldnames
        for r in rd:
            k = (r["post_id"], r["version"], r["axis"], r["model"], r["task"], r["prompt"], r["shots"])
            rows.setdefault(k, r)
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fields)
    w.writeheader()
    w.writerows(rows.values())
print(f"{out}: {len(rows)} rows from {len(ins)} files", file=sys.stderr)
