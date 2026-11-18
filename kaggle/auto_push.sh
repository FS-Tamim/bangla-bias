#!/bin/sh
# Wait for a Kaggle kernel to finish, download its output, run the analysis,
# then commit and push the results to GitHub.
#   sh kaggle/auto_push.sh tamim2500/bangla-bias-flip-run qwen
# Run from the repo root. Also downloads partial output if the run failed.
set -u
REF=$1
NAME=$2
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd)

while s=$(kaggle kernels status "$REF" 2>&1); echo "$s" | grep -qE "RUNNING|QUEUED"; do
    sleep 120
done
echo "$(date -u +%H:%M) $s"

OUT="results/$NAME"
mkdir -p "$OUT"
kaggle kernels output "$REF" -p "$OUT" -o || echo "download failed"

cd src
for ds in blp sentnob; do
    preds=$(find "$ROOT/$OUT" -name "*variants_${ds}.csv" 2>/dev/null)
    [ -z "$preds" ] && continue
    python analyze.py "../data/variants_${ds}.csv" $preds --out "../$OUT/results_${ds}.csv" \
        > "../$OUT/analysis_${ds}.txt" 2>&1
    python analyze.py "../data/variants_${ds}.csv" $preds --drop-clash --out "../$OUT/results_${ds}_dropclash.csv" \
        > "../$OUT/analysis_${ds}_dropclash.txt" 2>&1
    python token_analysis.py "../data/variants_${ds}.csv" $preds \
        > "../$OUT/tokens_${ds}.txt" 2>/dev/null || true
done
cd "$ROOT"

git add "$OUT"
git commit -m "Results: $NAME ($REF, $s)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || exit 0
for i in 1 2 3; do
    git pull --rebase -q && git -c credential.helper=manager push && break
    sleep 30
done
echo "done $NAME"
