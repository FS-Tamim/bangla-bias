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

## Data licences

BLP-2025 (BanglaMultiHate): CC BY-NC-SA 4.0. SentNoB: CC BY-ND 4.0, so swapped
SentNoB variants must not be redistributed publicly. Keep this repository **private**.
