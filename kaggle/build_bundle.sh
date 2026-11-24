#!/bin/sh
# Copy code + built data into kaggle/dataset/ for upload as the private Kaggle
# dataset tamim2500/bangla-bias-flip.
#   first time : sh build_bundle.sh && kaggle datasets create -p dataset
#   afterwards : sh build_bundle.sh && kaggle datasets version -p dataset -m "update"
#   run        : kaggle kernels push -p notebook --accelerator NvidiaTeslaT4
set -e
cd "$(dirname "$0")"
rm -rf dataset && mkdir dataset
cp ../src/counterfactual.py ../src/lexicon.py ../src/run_llm.py ../src/analyze.py ../src/train_banglabert.py ../src/translate.py ../src/check_translation.py ../src/explain.py dataset/
cp ../data/raw/blp25/1C_train.tsv dataset/blp25_train.tsv
cp ../data/raw/sentnob/Train.csv dataset/sentnob_train.csv
cp ../data/posts_blp.csv.train_exclude.txt dataset/train_exclude_blp.txt
cp ../data/variants_blp.csv ../data/variants_sentnob.csv ../data/fewshot_blp.csv ../data/fewshot_sentnob.csv dataset/
cp ../data/variants_templates.csv ../data/variants_blp_religion.csv ../data/fewshot_blp_paired.csv ../data/fewshot_blp_s12.csv ../data/fewshot_blp_s13.csv dataset/
# Partial LLM predictions, so finishing notebooks can resume instead of restarting.
mkdir -p dataset/preds
cp ../results/llama_gemma/preds/*.csv ../results/qwen/preds/*.csv dataset/preds/ 2>/dev/null || true
cp ../results/phase5/*/preds/*.csv dataset/preds/ 2>/dev/null || true
cat > dataset/dataset-metadata.json <<JSON
{
  "title": "bangla-bias-flip",
  "id": "${KAGGLE_USER:-tamim2500}/bangla-bias-flip",
  "licenses": [{"name": "CC-BY-NC-SA-4.0"}]
}
JSON
ls dataset
