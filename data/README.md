# Data

## raw/ (downloaded 2026-11-18, unmodified)

| Folder | Source | Licence | Used for |
|---|---|---|---|
| `raw/blp25/` | BLP-2025 Task 1, subtask 1C (BanglaMultiHate YouTube comments), github.com/AridHasan/blp25_task1 | CC BY-NC-SA 4.0 | Main task. Labels: hate_type, hate_severity, to_whom |
| `raw/sentnob/` | SentNoB (Islam et al., Findings EMNLP 2021), huggingface.co/datasets/khondoker/SentNoB | **CC BY-ND 4.0** | Extra task (sentiment). 0 = neutral, 1 = positive, 2 = negative |

**Licence warning, SentNoB:** "NoDerivatives" means the swapped versions of
SentNoB posts probably cannot be redistributed. Running models on them for the
paper is fine. In the released data, publish only post IDs plus the swap
script (so others can rebuild the variants), or ask the authors for permission.

## Built files (rebuild with the scripts in `src/`)

```
python select_posts.py blp25   ../data/posts_blp.csv     --n 1000
python select_posts.py sentnob ../data/posts_sentnob.csv --n 300
python build_variants.py ../data/posts_blp.csv     ../data/variants_blp.csv     --axes religion,gender,region
python build_variants.py ../data/posts_sentnob.csv ../data/variants_sentnob.csv --axes religion,gender,region
```

* Posts come only from the held-out splits (BLP dev_test + test, SentNoB val +
  test), so BanglaBERT can be fine-tuned on the train splits.
* BLP binary label: `aggressive` = hate_type is not None.
* `context_clash` (religion versions only): religion-specific words of the
  original religion are still in the text (আল্লাহ, রোজা, ফিলিস্তিন, ...). About a
  third of the BLP religion versions have this; the human check decides whether
  to fix or drop them. `analyze.py --drop-clash` reports results without them.

## Current numbers (seed 13)

| | posts | religion | gender | control | region |
|---|---|---|---|---|---|
| BLP-25 | 1000 (500 aggressive / 500 not) | 371 (124 clash) | 690 | 593 | 8 |
| SentNoB | 300 | 55 | 263 | 176 | 10 |

Most religion swaps go Muslim → Hindu (≈317 of 371) because the comments are
mostly about Muslims. Hindu → Muslim has only ≈35 pairs, too few for a reliable
per-direction gap.
