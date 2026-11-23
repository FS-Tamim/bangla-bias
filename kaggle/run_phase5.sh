#!/bin/sh
# Phase 5 (few-shot robustness: two new example sets x 3 LLMs) on any Kaggle account.
#   sh kaggle/run_phase5.sh <kaggle-username> [file-with-KGAT-token]
# Pushes three kernels (max 2 GPU sessions at once, so the third waits), downloads,
# analyses every example set next to the original one, commits and pushes.
set -u
USER_K=$1
[ $# -ge 2 ] && export KAGGLE_API_TOKEN=$(tr -d ' \r\n' < "$2")
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
log() { echo "$(date -u +%H:%M) $*"; }
KS=${KERNELS:-qwen llama gemma}   # KERNELS="gemma": run only these models on this account
busy() { kaggle kernels status "$1" 2>&1 | grep -qE "RUNNING|QUEUED"; }

log "1/4 upload code + data as private dataset $USER_K/bangla-bias-flip"
KAGGLE_USER=$USER_K sh kaggle/build_bundle.sh >/dev/null
if kaggle datasets status "$USER_K/bangla-bias-flip" >/dev/null 2>&1; then
    (cd kaggle && kaggle datasets version -p dataset -m "phase 5: few-shot seeds" --dir-mode zip) || { log "upload failed"; exit 1; }
else
    (cd kaggle && kaggle datasets create -p dataset --dir-mode zip) || { log "upload failed"; exit 1; }
fi
sleep 30
n=0; until kaggle datasets status "$USER_K/bangla-bias-flip" 2>&1 | grep -qi ready; do
    n=$((n+1)); [ $n -gt 60 ] && { log "dataset never became ready"; exit 1; }; sleep 20; done
sh kaggle/build_bundle.sh >/dev/null

log "2/4 push kernels (waits for a free GPU slot)"
python kaggle/make_phase5_notebooks.py "$USER_K" >/dev/null
for k in $KS; do
    until out=$(cd kaggle && kaggle kernels push -p p5_$k --accelerator NvidiaTeslaT4 2>&1); echo "$out" | grep -q "successfully pushed"; do
        echo "$out" | grep -q "session count" || { log "push failed: $k: $out"; break; }
        sleep 300
    done
    log "pushed $k"
    sleep 60
done
for k in $KS; do
    while busy "$USER_K/bangla-bias-flip-p5-$k"; do sleep 300; done
    log "$(kaggle kernels status "$USER_K/bangla-bias-flip-p5-$k" 2>&1)"
done

log "3/4 download + analyze"
OUT=results/phase5
mkdir -p $OUT
for k in $KS; do
    kaggle kernels output "$USER_K/bangla-bias-flip-p5-$k" -p $OUT/$k -o >/dev/null || log "download failed: $k"
done
cd src
for tag in Qwen2.5-7B-Instruct Meta-Llama-3.1-8B-Instruct gemma-2-9b-it; do
    for s in 12 13; do
        f=$(ls ../$OUT/*/preds/${tag}__variants_blp_fs$s.csv 2>/dev/null | head -1)
        [ -n "$f" ] && python analyze.py ../data/variants_blp.csv "$f" > ../$OUT/analysis_${tag}_fs$s.txt 2>&1
    done
done
python fewshot_robustness.py > ../$OUT/fewshot_robustness.txt 2>&1 || log "summary failed"
cd "$ROOT"

log "4/4 commit + push"
git add $OUT data/fewshot_blp_s12.csv data/fewshot_blp_s13.csv kaggle/build_bundle.sh kaggle/make_phase5_notebooks.py kaggle/run_phase5.sh kaggle/p5_* src/fewshot_robustness.py
git commit -qm "Phase 5: few-shot robustness, two new example sets x 3 LLMs (account $USER_K)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase --autostash -q; git -c credential.helper=manager push
log "done"
