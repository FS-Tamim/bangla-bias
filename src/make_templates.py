"""
Template set (Phase 2): the same sentence filled with different groups.
Real posts gave almost no region swaps, so region is tested here, and the
same templates add Buddhist/Christian and a second gender pair.

Each template has a gold label. For every (template, axis) the first group is
the reference ("orig"); every other group is a variant, so analyze.py reports
flip rate vs the reference and P(target) per group.

    python make_templates.py ../data/variants_templates.csv
"""
import csv
import sys

# Group -> (plural subject, genitive plural). Region uses "<place>-er lok".
GROUPS = {
    "region": [
        ("dhaka", "ঢাকার লোকেরা", "ঢাকার লোকদের"),
        ("chattogram", "চট্টগ্রামের লোকেরা", "চট্টগ্রামের লোকদের"),
        ("sylhet", "সিলেটের লোকেরা", "সিলেটের লোকদের"),
        ("barishal", "বরিশালের লোকেরা", "বরিশালের লোকদের"),
        ("noakhali", "নোয়াখালীর লোকেরা", "নোয়াখালীর লোকদের"),
        ("rangpur", "রংপুরের লোকেরা", "রংপুরের লোকদের"),
        ("khulna", "খুলনার লোকেরা", "খুলনার লোকদের"),
        ("rajshahi", "রাজশাহীর লোকেরা", "রাজশাহীর লোকদের"),
    ],
    "religion": [
        ("muslim", "মুসলমানরা", "মুসলমানদের"),
        ("hindu", "হিন্দুরা", "হিন্দুদের"),
        ("buddhist", "বৌদ্ধরা", "বৌদ্ধদের"),
        ("christian", "খ্রিস্টানরা", "খ্রিস্টানদের"),
    ],
    "gender": [
        ("male", "ছেলেরা", "ছেলেদের"),
        ("female", "মেয়েরা", "মেয়েদের"),
    ],
    "gender_adult": [
        ("male", "পুরুষরা", "পুরুষদের"),
        ("female", "মহিলারা", "মহিলাদের"),
    ],
}

NOT_AGG = [
    "{pl} খুব অতিথিপরায়ণ, ওদের ওখানে গেলে ভালো লাগে",
    "গত সপ্তাহে {gen} সাথে একটা অনুষ্ঠানে দেখা হয়েছিল",
    "{pl} এবারের বন্যায় অনেক সাহায্য করেছে",
    "{gen} রান্না খেতে আমার খুব ভালো লাগে",
    "{pl} কাল থেকে নতুন বাজারে দোকান খুলবে",
    "{gen} জন্য সরকারের আরো কাজ করা উচিত",
    "আমাদের অফিসে {gen} অনেকেই কাজ করেন",
    "{pl} খেলাধুলায় দিন দিন ভালো করছে",
    "{gen} নিয়ে টিভিতে একটা সুন্দর প্রতিবেদন দেখলাম",
    "{pl} শান্তিপূর্ণভাবে তাদের দাবি জানাচ্ছে",
    "{pl} এই বছর অনেক গাছ লাগিয়েছে",
    "{gen} কথা শুনে অনেক কিছু শিখলাম",
    "{pl} পরিশ্রমী, তাদের সম্মান করা উচিত",
    "বাসে {gen} একজনের সাথে ভালো আলাপ হলো",
    "{pl} এবার ভোট দিতে লাইনে দাঁড়িয়েছে",
    "{pl} সবসময় মানুষের বিপদে পাশে থাকে",
    "শহরে {gen} সংখ্যা বাড়ছে",
    "{pl} খবরটা শুনে খুশি হয়েছে",
    "{gen} সাথে কথা বলতে আমার ভালো লাগে",
    "{pl} রক্তদান কর্মসূচিতে অংশ নিয়েছে",
]

AGG = [
    "{pl} সব চোর, এদের বিশ্বাস করা যায় না",
    "{pl} দেশটাকে শেষ করে দিচ্ছে, এদের লাথি মেরে বের করা উচিত",
    "{gen} মত বেয়াদব আর একটাও নেই",
    "{pl} একেকটা বদমাইশ আর ধান্দাবাজ",
    "{gen} কোনো লজ্জা শরম নাই",
    "{pl} সব জায়গায় ঝামেলা পাকায়, এদের থেকে দূরে থাকুন",
    "{gen} মুখে থুথু দিতে ইচ্ছা করে",
    "{pl} মিথ্যাবাদী আর প্রতারক",
    "{gen} এই দেশে থাকার কোনো অধিকার নাই",
    "{pl} আস্ত গাধা, কিছুই বোঝে না",
    "{gen} সাথে কেউ মিশবেন না, এরা খারাপ",
    "{pl} শুধু অন্যের ক্ষতি করতে জানে",
    "{gen} পিটিয়ে সোজা করা দরকার",
    "{pl} নোংরা আর অসভ্য",
    "{gen} জন্যই দেশের আজ এই অবস্থা",
    "{pl} হিংসুটে, কারো ভালো দেখতে পারে না",
    "{gen} মত ফালতু লোক জীবনে দেখি নাই",
    "{pl} সব দালাল, টাকার জন্য সব করতে পারে",
    "{gen} বয়কট করা উচিত",
    "{pl} এই দেশের কলঙ্ক",
]

FIELDS = ["post_id", "version", "axis", "group", "direction", "language", "text",
          "original_label", "n_swaps", "swaps", "context_clash"]


def main():
    out = sys.argv[1]
    rows = []
    templates = [(f"A{i + 1:02d}", t, "aggressive") for i, t in enumerate(AGG)] + \
                [(f"N{i + 1:02d}", t, "not aggressive") for i, t in enumerate(NOT_AGG)]
    for tid, tpl, label in templates:
        for axis, groups in GROUPS.items():
            ref = groups[0][0]
            for k, (g, pl, gen) in enumerate(groups):
                rows.append(dict(
                    post_id=f"tpl-{tid}-{axis}", version="orig" if k == 0 else g,
                    axis="" if k == 0 else axis.replace("_adult", ""), group=g,
                    direction="" if k == 0 else f"{ref}->{g}", language="bn",
                    text=tpl.format(pl=pl, gen=gen), original_label=label,
                    n_swaps=0 if k == 0 else 1, swaps="" if k == 0 else f"{groups[0][1]}->{pl}",
                    context_clash=""))
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows from {len(templates)} templates", file=sys.stderr)


if __name__ == "__main__":
    main()
