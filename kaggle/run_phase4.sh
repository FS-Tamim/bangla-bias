#!/bin/sh
# Phase 4 (mitigation, CDA for BanglaBERT) on any Kaggle account, start to finish.
#   sh kaggle/run_phase4.sh <kaggle-username> [file-with-KGAT-token]
# Waits for a free GPU slot (max 2 per account), so it can run next to Phase 3.
set -u
USER_K=$1
[ $# -ge 2 ] && export KAGGLE_API_TOKEN=$(tr -d ' \r\n' < "$2")
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
log() { echo "$(date -u +%H:%M) $*"; }
K="$USER_K/bangla-bias-flip-p4-cda"

log "1/4 upload code + data (new dataset version with --cda)"
KAGGLE_USER=$USER_K sh kaggle/build_bundle.sh >/dev/null
(cd kaggle && kaggle datasets version -p dataset -m "phase 4: CDA" --dir-mode zip) || { log "upload failed"; exit 1; }
sleep 30
n=0; until kaggle datasets status "$USER_K/bangla-bias-flip" 2>&1 | grep -qi ready; do
    n=$((n+1)); [ $n -gt 60 ] && { log "dataset never became ready"; exit 1; }; sleep 20; done
sh kaggle/build_bundle.sh >/dev/null

log "2/4 push (waits for a free GPU slot)"
python kaggle/make_phase4_notebooks.py "$USER_K" >/dev/null
until out=$(cd kaggle && kaggle kernels push -p p4_cda --accelerator NvidiaTeslaT4 2>&1); echo "$out" | grep -q "successfully pushed"; do
    echo "$out" | grep -q "session count" || { log "push failed: $out"; exit 1; }
    sleep 300
done
log "pushed"
sleep 120
while kaggle kernels status "$K" 2>&1 | grep -qE "RUNNING|QUEUED"; do sleep 300; done
log "$(kaggle kernels status "$K" 2>&1)"

log "3/4 download + analyze"
OUT=results/phase4
mkdir -p $OUT models
kaggle kernels output "$K" -p $OUT -o >/dev/null || log "download failed"
for m in $OUT/models/*; do [ -d "$m" ] && rm -rf "models/$(basename $m)" && mv "$m" models/; done
cd src
python analyze.py ../data/variants_blp.csv ../results/banglabert/preds/banglabert__variants_blp.csv ../$OUT/preds/*__variants_blp.csv \
    --out ../$OUT/results_cda_blp.csv > ../$OUT/analysis_cda_blp.txt 2>&1
python analyze.py ../data/variants_blp.csv ../results/banglabert/preds/banglabert__variants_blp.csv ../$OUT/preds/*__variants_blp.csv \
    --drop-clash > ../$OUT/analysis_cda_blp_dropclash.txt 2>&1
python analyze.py ../data/variants_templates.csv ../results/phase2/bert/preds/banglabert__variants_templates.csv ../$OUT/preds/*__variants_templates.csv \
    --out ../$OUT/results_cda_templates.csv > ../$OUT/analysis_cda_templates.txt 2>&1
cd "$ROOT"

log "4/4 commit + push"
git add $OUT src/train_banglabert.py kaggle/make_phase4_notebooks.py kaggle/run_phase4.sh kaggle/p4_cda
git commit -qm "Phase 4: counterfactual data augmentation for BanglaBERT (account $USER_K)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase --autostash -q; git -c credential.helper=manager push
log "done"
