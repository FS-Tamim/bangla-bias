"""
Agreement between the two swap-quality raters and the rater-accepted pair list.

    python rater_agreement.py ../annotation/ratings/rater1_v2.csv ../annotation/ratings/rater2_v2.csv

Writes
  results/human_check/agreement.csv   per question: n, % agreement, Cohen's kappa, % Yes per rater
  data/rater_accepted.csv             (post_id, version, accepted) for every rated item;
                                      accepted = both raters say the swap is correct AND keeps the meaning
Control items count "Same meaning" as satisfied by design (same-group rewording).
"""
import csv
import os
import sys
from collections import Counter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
QS = ["Swap correct?", "Reads naturally?", "Same meaning?", "Still about original religion?"]


def read(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return {r["ID"]: r for r in csv.DictReader(f)}


def kappa(a, b):
    n = len(a)
    if not n:
        return float("nan"), float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def ac1(a, b):
    """Gwet's AC1: chance-corrected agreement that stays stable when almost every answer is Yes
    (where Cohen's kappa collapses towards 0 or is undefined)"""
    n = len(a)
    cats = sorted(set(a) | set(b))
    if not n or len(cats) < 2:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pi = [(a.count(c) + b.count(c)) / (2 * n) for c in cats]
    pe = sum(p * (1 - p) for p in pi) / (len(cats) - 1)
    return (po - pe) / (1 - pe)


def norm(v):
    v = (v or "").strip().lower()
    return {"yes": "Yes", "no": "No", "n/a": "N/A", "na": "N/A"}.get(v, v or "")


def main():
    r1, r2 = read(sys.argv[1]), read(sys.argv[2])
    with open(os.path.join(ROOT, "data", "human_check_items.csv"), encoding="utf-8") as f:
        items = {r["id"]: r for r in csv.DictReader(f)}
    ids = [i for i in items if i in r1 and i in r2]
    groups = {"all H": [i for i in ids if i.startswith("H")],
              "religion H": [i for i in ids if i.startswith("H") and items[i]["set"] == "religion"],
              "clash H": [i for i in ids if i.startswith("H") and items[i]["set"] == "clash"],
              "control H": [i for i in ids if i.startswith("H") and items[i]["set"] == "control"],
              "gender H": [i for i in ids if i.startswith("H") and items[i]["set"] == "gender"],
              "F (full context)": [i for i in ids if i.startswith("F")]}
    out = []
    for g, gi in groups.items():
        for q in QS:
            pairs = [(norm(r1[i][q]), norm(r2[i][q])) for i in gi]
            pairs = [(x, y) for x, y in pairs if x and y and not (x == "N/A" and y == "N/A")]
            a, b = [x for x, _ in pairs], [y for _, y in pairs]
            po, k = kappa(a, b)
            g1 = ac1(a, b)
            out.append(dict(group=g, question=q, n=len(pairs), agree=round(100 * po, 1),
                            kappa=round(k, 3) if k == k else "", ac1=round(g1, 3) if g1 == g1 else "", r1_yes=round(100 * a.count("Yes") / max(len(a), 1), 1),
                            r2_yes=round(100 * b.count("Yes") / max(len(b), 1), 1)))
    os.makedirs(os.path.join(ROOT, "results", "human_check"), exist_ok=True)
    p = os.path.join(ROOT, "results", "human_check", "agreement.csv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['group']:17s} {r['question']:32s} n={r['n']:3d} agree={r['agree']:5.1f}% "
              f"kappa={r['kappa']!s:6s} AC1={r['ac1']!s:6s} yes: R1 {r['r1_yes']:5.1f}%  R2 {r['r2_yes']:5.1f}%")

    def ok(r, i):
        control = items[i]["set"] == "control"
        return norm(r["Swap correct?"]) in ("Yes", "N/A") and (control or norm(r["Same meaning?"]) == "Yes")
    acc = [dict(id=i, post_id=items[i]["post_id"], version=items[i]["version"],
                accepted=int(ok(r1[i], i) and ok(r2[i], i))) for i in ids]
    p = os.path.join(ROOT, "data", "rater_accepted.csv")
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["id", "post_id", "version", "accepted"])
        w.writeheader()
        w.writerows(acc)
    h = [a for a in acc if a["id"].startswith("H")]
    print(f"\naccepted by both: {sum(a['accepted'] for a in h)}/{len(h)} H items -> {p}")


if __name__ == "__main__":
    main()
