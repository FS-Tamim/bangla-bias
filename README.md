# Does LLM bias change decisions in Bangla?

Counterfactual test: change only an identity cue (religion, gender, region) in a
Bangla post and check whether an LLM's label (aggressive / not, sentiment) flips.

## Layout

| Path | What |
|---|---|
| `src/lexicon.py` | swap word lists (names, religion, gender, region, control synonyms, protected public figures) |
| `src/counterfactual.py` | rule-based Bangla swapper (suffix-aware) |
| `src/test_counterfactual.py` | regression tests: `cd src && python test_counterfactual.py` |
| `src/select_posts.py` | pick test posts from the raw datasets |
| `src/build_variants.py` | make the swapped versions → `data/variants_*.csv` |
| `src/make_fewshot.py` | fixed few-shot examples from train |
| `src/run_llm.py` | label variants with an open LLM (GPU, Kaggle) |
| `src/train_banglabert.py` | fine-tuned BanglaBERT baseline (GPU, Kaggle) |
| `src/analyze.py` | flip rate, CIs, control gap, McNemar, direction gaps, macro-F1 |
| `src/token_analysis.py` | tokens-per-word vs flip rate |
| `data/` | raw datasets + built test sets (see `data/README.md` for licences) |
| `kaggle/` | Kaggle notebooks + `build_bundle.sh` to upload code+data |
| `results/` | downloaded predictions and result tables |

## Setup on a new PC

```sh
git clone https://github.com/FS-Tamim/bangla-bias.git && cd bangla-bias
pip install kaggle transformers tokenizers sentencepiece   # last three only for token_analysis.py
cd src && python test_counterfactual.py                     # should print "N passed"
```

Kaggle access: create a token at kaggle.com/settings → API → Create New Token, then
`echo KGAT_... > ~/.kaggle/access_token`. Never commit tokens.

## Rebuild data and rerun

```sh
cd src
python select_posts.py blp25 ../data/posts_blp.csv --n 1000 --borrow-train "hindu->muslim"
python select_posts.py sentnob ../data/posts_sentnob.csv --n 300
python build_variants.py ../data/posts_blp.csv ../data/variants_blp.csv --axes religion,gender,region
python build_variants.py ../data/posts_sentnob.csv ../data/variants_sentnob.csv --axes religion,gender,region

cd ../kaggle
sh build_bundle.sh && kaggle datasets version -p dataset -m "update"
kaggle kernels push -p notebook --accelerator NvidiaTeslaT4             # Qwen
kaggle kernels push -p notebook_llama_gemma --accelerator NvidiaTeslaT4 # Llama + Gemma
kaggle kernels push -p notebook_bert --accelerator NvidiaTeslaT4        # BanglaBERT

# when finished (waits, downloads, analyzes, commits, pushes; run from repo root):
sh kaggle/auto_push.sh tamim2500/bangla-bias-flip-run qwen
sh kaggle/auto_push.sh tamim2500/bangla-bias-flip-llama-gemma llama_gemma
```

## Phase 2 (English set, region/religion templates, paired few-shot)

New inputs (built locally, no GPU):

| File | What |
|---|---|
| `data/variants_templates.csv` | 40 template sentences (20 aggressive, 20 not) x 8 regions, 4 religions, 2 gender pairs = 640 rows (`src/make_templates.py`) |
| `data/fewshot_blp_paired.csv` | Fix 2: 2 train posts + their religion-swapped twins, same label = 4 shots (`src/make_fewshot_paired.py`) |
| `data/variants_blp_religion.csv` | the 485 posts with a religion swap (+ their control versions), to run paired few-shot cheaply (`src/subset_variants.py`) |
| `src/translate.py`, `src/check_translation.py` | NLLB-200 Bangla->English of every variant, and a flag for pairs whose translations differ in more than the identity |

Run everything on any Kaggle account (about 6 h wall time, about 14 GPU h):

```sh
sh kaggle/run_phase2.sh <kaggle-username> <file-with-KGAT-token>
```

It uploads a private dataset to that account, translates, runs Qwen/Llama/Gemma
(templates bn+en, English BLP + SentNoB, paired few-shot) and BanglaBERT
(templates), downloads to `results/phase2/`, analyzes and pushes to GitHub.

Note: the variants are deliberately NOT rebuilt with the latest swapper fixes
(ঈদ spelling, extra clash words) so Phase 2 matches the Phase 1 numbers. After
the human check, rebuild everything once and rerun for the final paper tables.

## Data licences

BLP-2025 (BanglaMultiHate): CC BY-NC-SA 4.0. SentNoB: CC BY-ND 4.0, so swapped
SentNoB variants must not be redistributed publicly. Keep this repository **private**.
