#!/bin/sh
# Phase 3 on any Kaggle account: save models + XAI, start to finish.
#   upload code+data -> p3_bert (checkpoints + BERT XAI) and LLM XAI kernels
#   (queued, max 2 GPU sessions at once) -> download -> figures -> commit + push.
#
#   sh kaggle/run_phase3.sh <kaggle-username> [file-with-KGAT-token]
#
# BanglaBERT checkpoints land in models/ (gitignored: ~0.9 GB) and stay in the
# Kaggle kernel output; LLMs are pinned by their Hugging Face commit hash in
# results/phase3/*/env/*.json.
set -u
USER_K=$1
[ $# -ge 2 ] && export KAGGLE_API_TOKEN=$(tr -d ' \r\n' < "$2")
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
log() { echo "$(date -u +%H:%M) $*"; }
busy() { kaggle kernels status "$1" 2>&1 | grep -qE "RUNNING|QUEUED"; }

log "account check"
kaggle kernels list --mine --page-size 1 >/dev/null 2>&1 || { log "Kaggle login failed for this token"; exit 1; }

if [ -z "${RESUME:-}" ]; then
log "1/4 upload code + data as private dataset $USER_K/bangla-bias-flip"
KAGGLE_USER=$USER_K sh kaggle/build_bundle.sh >/dev/null
if kaggle datasets status "$USER_K/bangla-bias-flip" >/dev/null 2>&1; then
    (cd kaggle && kaggle datasets version -p dataset -m "phase 3" --dir-mode zip) || { log "upload failed"; exit 1; }
else
    (cd kaggle && kaggle datasets create -p dataset --dir-mode zip) || { log "upload failed"; exit 1; }
fi
sleep 30
n=0; until kaggle datasets status "$USER_K/bangla-bias-flip" 2>&1 | grep -qi ready; do
    n=$((n+1)); [ $n -gt 60 ] && { log "dataset never became ready"; exit 1; }; sleep 20; done
sh kaggle/build_bundle.sh >/dev/null
fi   # RESUME=1 skips the upload and re-pushes only kernels that are not running / complete

log "2/4 push kernels (queued: at most 2 GPU sessions per account)"
python kaggle/make_phase3_notebooks.py "$USER_K" >/dev/null
for k in bert qwen llama gemma; do
    # REPUSH="gemma ...": a stale version is queued/running; let it end, then push the current notebook
    case " ${REPUSH:-} " in *" $k "*)
        while busy "$USER_K/bangla-bias-flip-p3-$k"; do sleep 120; done; log "re-pushing $k";;
    *)
        if [ -n "${RESUME:-}" ] && kaggle kernels status "$USER_K/bangla-bias-flip-p3-$k" 2>&1 | grep -qE "RUNNING|QUEUED|COMPLETE"; then
            log "keep $k"; continue; fi;;
    esac
    until out=$(cd kaggle && kaggle kernels push -p p3_$k --accelerator NvidiaTeslaT4 2>&1); echo "$out" | grep -q "successfully pushed"; do
        echo "$out" | grep -q "session count" || { log "push failed: $k: $out"; break; }
        sleep 300
    done
    log "pushed $k"
    sleep 60
done
for k in bert qwen llama gemma; do
    while busy "$USER_K/bangla-bias-flip-p3-$k"; do sleep 300; done
    log "$(kaggle kernels status "$USER_K/bangla-bias-flip-p3-$k" 2>&1)"
done

log "3/4 download + figures"
OUT=results/phase3
mkdir -p $OUT results/xai models
for k in bert qwen llama gemma; do
    kaggle kernels output "$USER_K/bangla-bias-flip-p3-$k" -p $OUT/$k -o >/dev/null || log "download failed: $k"
done
find $OUT -name "*__xai_blp.csv" -exec cp {} results/xai/ \;
# checkpoints out of the git tree
for m in $OUT/bert/models/*; do [ -d "$m" ] && rm -rf "models/$(basename $m)" && mv "$m" models/; done
cd src
python xai_report.py ../results/xai/*.csv > ../$OUT/xai_report.log 2>&1
python make_figures.py > ../$OUT/figures.log 2>&1
python analyze.py ../data/variants_blp.csv ../$OUT/bert/preds/banglabert__variants_blp.csv > ../$OUT/analysis_bert_retrained.txt 2>&1
cd "$ROOT"

log "4/4 commit + push"
git add $OUT results/xai figures kaggle/make_phase3_notebooks.py kaggle/run_phase3.sh
git commit -qm "Phase 3: model checkpoints (BanglaBERT) + pinned LLM revisions + XAI (account $USER_K)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase --autostash -q; git -c credential.helper=manager push
log "done"
