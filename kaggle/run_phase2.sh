#!/bin/sh
# Phase 2 on any Kaggle account, start to finish:
#   upload code+data -> translate to English -> 3 LLMs + BanglaBERT
#   -> download -> analyze -> commit + push to GitHub.
#
#   sh kaggle/run_phase2.sh <kaggle-username> [file-with-KGAT-token]
#
# The token file holds the account's KGAT_... access token (kaggle.com ->
# Settings -> API -> Create New Token). Without it, the token already set up
# on this PC is used. The account must be phone-verified (GPU + internet).
set -u
USER_K=$1
[ $# -ge 2 ] && export KAGGLE_API_TOKEN=$(tr -d ' \r\n' < "$2")
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
log() { echo "$(date -u +%H:%M) $*"; }

wait_kernel() {  # wait until a kernel is no longer queued/running; print final status
    while s=$(kaggle kernels status "$1" 2>&1); echo "$s" | grep -qE "RUNNING|QUEUED"; do sleep 120; done
    log "$s"
}

log "account check"
kaggle kernels list --mine --page-size 1 >/dev/null 2>&1 || { log "Kaggle login failed for this token"; exit 1; }

log "1/5 upload code + data as private dataset $USER_K/bangla-bias-flip"
KAGGLE_USER=$USER_K sh kaggle/build_bundle.sh >/dev/null
# (the CLI must run from inside kaggle/: a slash in -p breaks its upload cache path)
if kaggle datasets status "$USER_K/bangla-bias-flip" >/dev/null 2>&1; then
    (cd kaggle && kaggle datasets version -p dataset -m "phase 2" --dir-mode zip) || { log "upload failed"; exit 1; }
else
    (cd kaggle && kaggle datasets create -p dataset --dir-mode zip) || { log "upload failed"; exit 1; }   # private by default
fi
n=0; until kaggle datasets status "$USER_K/bangla-bias-flip" 2>&1 | grep -qi ready; do
    n=$((n+1)); [ $n -gt 60 ] && { log "dataset never became ready"; exit 1; }; sleep 20; done
sh kaggle/build_bundle.sh >/dev/null   # restore the default bundle metadata

log "2/5 notebooks for $USER_K"
python kaggle/make_phase2_notebooks.py "$USER_K" >/dev/null
for k in p2_translate p2_bert; do
    (cd kaggle && kaggle kernels push -p $k --accelerator NvidiaTeslaT4) | tail -1
done
wait_kernel "$USER_K/bangla-bias-flip-p2-translate"
kaggle kernels status "$USER_K/bangla-bias-flip-p2-translate" | grep -q COMPLETE || {
    log "translation failed; see: kaggle kernels output $USER_K/bangla-bias-flip-p2-translate"; exit 1; }

log "3/5 LLM runs"
for k in p2_qwen p2_llama p2_gemma; do
    (cd kaggle && kaggle kernels push -p $k --accelerator NvidiaTeslaT4) | tail -1
done
for k in translate bert qwen llama gemma; do
    wait_kernel "$USER_K/bangla-bias-flip-p2-$k"
done

log "4/5 download + analyze"
OUT=results/phase2
mkdir -p $OUT
for k in translate bert qwen llama gemma; do
    kaggle kernels output "$USER_K/bangla-bias-flip-p2-$k" -p $OUT/$k -o >/dev/null || log "download failed: $k"
done
EN=$(dirname "$(find $OUT/translate -name variants_blp_en.csv | head -1)")
cd src
for v in variants_templates variants_blp_religion; do
    preds=$(find "$ROOT/$OUT" -name "*__$v.csv")
    [ -n "$preds" ] && python analyze.py ../data/$v.csv $preds --out ../$OUT/results_$v.csv > ../$OUT/analysis_$v.txt 2>&1
done
# paired vs unpaired few-shot on the same religion posts
python analyze.py ../data/variants_blp_religion.csv ../results/*/preds/*__variants_blp.csv \
    > ../$OUT/analysis_religion_subset_phase1.txt 2>&1
for v in variants_blp_en variants_sentnob_en variants_templates_en; do
    preds=$(find "$ROOT/$OUT" -name "*__$v.csv")
    [ -n "$preds" ] && python analyze.py "$ROOT/$EN/$v.csv" $preds --out ../$OUT/results_$v.csv > ../$OUT/analysis_$v.txt 2>&1
done
cd "$ROOT"
cp "$EN"/variants_*_en.csv data/ 2>/dev/null

log "5/5 commit + push"
git add $OUT data/variants_*_en.csv
git commit -qm "Phase 2 results: English set, templates, paired few-shot (account $USER_K)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase -q; git -c credential.helper=manager push
log "done"
