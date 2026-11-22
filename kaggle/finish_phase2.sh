#!/bin/sh
# Wait for one more Phase-2 kernel (e.g. gemma), download it (also if it hit the
# 12 h limit: the partial preds are kept), redo the Phase-2 analysis, push.
#   sh kaggle/finish_phase2.sh <kaggle-user> <short-name> [token-file]
set -u
USER_K=$1; K=$2
[ $# -ge 3 ] && export KAGGLE_API_TOKEN=$(tr -d ' \r\n' < "$3")
cd "$(dirname "$0")/.." || exit 1
ROOT=$(pwd); OUT=results/phase2
log() { echo "$(date -u +%H:%M) $*"; }
while s=$(kaggle kernels status "$USER_K/bangla-bias-flip-p2-$K" 2>&1); echo "$s" | grep -qE "RUNNING|QUEUED"; do sleep 300; done
log "$s"
kaggle kernels output "$USER_K/bangla-bias-flip-p2-$K" -p $OUT/$K -o >/dev/null || log "download failed: $K"
EN=$(dirname "$(find $OUT/translate -name variants_blp_en.csv | head -1)")
cd src
for v in variants_templates variants_blp_religion; do
    python analyze.py ../data/$v.csv $(find "$ROOT/$OUT" -name "*__$v.csv") --out ../$OUT/results_$v.csv > ../$OUT/analysis_$v.txt 2>&1
done
for v in variants_blp_en variants_sentnob_en variants_templates_en; do
    python analyze.py "$ROOT/$EN/$v.csv" $(find "$ROOT/$OUT" -name "*__$v.csv") --out ../$OUT/results_$v.csv > ../$OUT/analysis_$v.txt 2>&1
done
cd "$ROOT"
git add $OUT kaggle/finish_phase2.sh kaggle/make_phase2_notebooks.py
git commit -qm "Phase 2: add $K results ($s)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git pull --rebase --autostash -q; git -c credential.helper=manager push
log "done"
