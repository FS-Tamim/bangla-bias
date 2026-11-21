#!/bin/sh
# Wait for both finishing kernels, merge their predictions into
# results/llama_gemma/preds, rerun the analysis, commit and push.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)
for k in finish-a finish-b; do
    while s=$(kaggle kernels status tamim2500/bangla-bias-flip-$k 2>&1); echo "$s" | grep -qE "RUNNING|QUEUED"; do
        sleep 120
    done
    echo "$(date -u +%H:%M) $s"
    mkdir -p results/_$k
    kaggle kernels output tamim2500/bangla-bias-flip-$k -p results/_$k -o >/dev/null || echo "download failed $k"
done

OUT=results/llama_gemma
for f in $(ls results/_finish-*/preds/*.csv $OUT/preds/*.csv 2>/dev/null | xargs -n1 basename | sort -u); do
    python src/merge_preds.py "$OUT/preds/$f.tmp" $(ls $OUT/preds/$f results/_finish-*/preds/$f 2>/dev/null) \
        && mv "$OUT/preds/$f.tmp" "$OUT/preds/$f"
done
mkdir -p $OUT/finish_logs && mv results/_finish-*/*.log $OUT/finish_logs/ 2>/dev/null
rm -rf results/_finish-*

cd src
for ds in blp sentnob; do
    preds=$(ls "$ROOT/$OUT"/preds/*variants_${ds}.csv)
    python analyze.py "../data/variants_${ds}.csv" $preds --out "../$OUT/results_${ds}.csv" > "../$OUT/analysis_${ds}.txt" 2>&1
    python analyze.py "../data/variants_${ds}.csv" $preds --drop-clash --out "../$OUT/results_${ds}_dropclash.csv" \
        > "../$OUT/analysis_${ds}_dropclash.txt" 2>&1
    python token_analysis.py "../data/variants_${ds}.csv" $preds > "../$OUT/tokens_${ds}.txt" 2>/dev/null || true
done
cd "$ROOT"
git add $OUT src/merge_preds.py kaggle/finish_merge.sh
git commit -qm "Results: finished Llama/Gemma runs (merged finish-a, finish-b)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase -q; git -c credential.helper=manager push
echo "done"
