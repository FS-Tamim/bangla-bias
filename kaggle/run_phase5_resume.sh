#!/bin/sh
# Finish the Phase 5 seed-13 passes that hit Kaggle's 12 h limit (Qwen, Llama).
# run_llm.py resumes from the partial CSV shipped in the dataset, so only the missing rows run.
#   sh kaggle/run_phase5_resume.sh
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
log() { echo "$(date -u -d '+6 hours' +%H:%M) BD $*"; }
JOBS="qwen:tamim2500:$HOME/.kaggle/access_token llama:zaimataheri1704054:$HOME/.kaggle_team2/access_token"
tok() { tr -d ' \r\n' < "$1"; }

for j in $JOBS; do
    k=${j%%:*}; rest=${j#*:}; u=${rest%%:*}; t=${rest#*:}
    export KAGGLE_API_TOKEN=$(tok "$t")
    log "upload dataset ($u) with partial preds"
    KAGGLE_USER=$u sh kaggle/build_bundle.sh >/dev/null
    (cd kaggle && kaggle datasets version -p dataset -m "phase 5 resume seed 13" --dir-mode zip) || { log "upload failed $u"; exit 1; }
    sleep 30
    n=0; until kaggle datasets status "$u/bangla-bias-flip" 2>&1 | grep -qi ready; do
        n=$((n+1)); [ $n -gt 60 ] && { log "dataset never ready $u"; exit 1; }; sleep 20; done
    SEEDS=13 python kaggle/make_phase5_notebooks.py "$u" >/dev/null
    until out=$(cd kaggle && kaggle kernels push -p p5_$k --accelerator NvidiaTeslaT4 2>&1); echo "$out" | grep -q "successfully pushed"; do
        echo "$out" | grep -q "session count" || { log "push failed $k: $out"; exit 1; }
        sleep 300
    done
    log "pushed $k on $u"
    sleep 60
done
KAGGLE_USER=tamim2500 sh kaggle/build_bundle.sh >/dev/null
SEEDS="12 13" python kaggle/make_phase5_notebooks.py tamim2500 >/dev/null

for j in $JOBS; do
    k=${j%%:*}; rest=${j#*:}; u=${rest%%:*}; t=${rest#*:}
    export KAGGLE_API_TOKEN=$(tok "$t")
    while kaggle kernels status "$u/bangla-bias-flip-p5-$k" 2>&1 | grep -qE "RUNNING|QUEUED"; do sleep 300; done
    log "$(kaggle kernels status "$u/bangla-bias-flip-p5-$k" 2>&1)"
    tmp=results/phase5/_resume_$k; rm -rf $tmp
    kaggle kernels output "$u/bangla-bias-flip-p5-$k" -p $tmp -o >/dev/null || log "download failed $k"
    f=$(ls $tmp/preds/*__variants_blp_fs13.csv 2>/dev/null | head -1)
    if [ -n "$f" ]; then
        log "$k fs13 rows: $(($(wc -l < "$f") - 1))"
        cp "$f" "$f.run.json" results/phase5/$k/preds/ 2>/dev/null
    fi
    rm -rf $tmp
done

cd src
for tag in Qwen2.5-7B-Instruct Meta-Llama-3.1-8B-Instruct; do
    f=$(ls ../results/phase5/*/preds/${tag}__variants_blp_fs13.csv | head -1)
    python analyze.py ../data/variants_blp.csv "$f" > ../results/phase5/analysis_${tag}_fs13.txt 2>&1
done
python fewshot_robustness.py > ../results/phase5/fewshot_robustness.txt 2>&1 || log "summary failed"
cd "$ROOT"
git add results/phase5 kaggle/build_bundle.sh kaggle/make_phase5_notebooks.py kaggle/run_phase5_resume.sh
git commit -qm "Phase 5: finish seed-13 passes for Qwen and Llama (resumed after 12 h limit)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase --autostash -q; git -c credential.helper=manager push
log "done"
