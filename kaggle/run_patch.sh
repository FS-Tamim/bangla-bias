#!/bin/sh
# Targeted rerun of the BLP rows changed by the swapper fix (src/patch_variants.py).
#   python src/patch_variants.py prep <old variants_blp.csv>   (first)
#   sh kaggle/run_patch.sh
# JOBS: kernel:account:tokenfile. LLMs need a GPU account; bert runs on CPU.
set -u
cd "$(dirname "$0")/.." || exit 1
log() { echo "$(date -u -d '+6 hours' +%H:%M) BD $*"; }
JOBS=${JOBS:-"qwen:tamim2500:$HOME/.kaggle/access_token llama:tamim2500:$HOME/.kaggle/access_token gemma:zaimataheri1704054:$HOME/.kaggle_team2/access_token bert:zaimataheri1704054:$HOME/.kaggle_team2/access_token"}
tok() { tr -d ' \r\n' < "$1"; }

upload() {  # dir user slug
    printf '{"title": "%s", "id": "%s/%s", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}' "$3" "$2" "$3" > "$1/dataset-metadata.json"
    if kaggle datasets status "$2/$3" >/dev/null 2>&1; then
        (cd "$(dirname "$1")" && kaggle datasets version -p "$(basename "$1")" -m "patch" --dir-mode zip >/dev/null) || return 1
    else
        (cd "$(dirname "$1")" && kaggle datasets create -p "$(basename "$1")" --dir-mode zip >/dev/null) || return 1
    fi
    sleep 30
    n=0; until kaggle datasets status "$2/$3" 2>&1 | grep -qi ready; do
        n=$((n+1)); [ $n -gt 90 ] && return 1; sleep 20; done
}

done_users=""
for j in $JOBS; do
    k=${j%%:*}; rest=${j#*:}; u=${rest%%:*}; t=${rest#*:}
    export KAGGLE_API_TOKEN=$(tok "$t")
    case " $done_users " in *" $u "*) ;; *)
        log "upload patch data ($u)"; upload kaggle/patch_dataset "$u" bangla-bias-patch || { log "upload failed $u"; exit 1; }
        done_users="$done_users $u";; esac
    if [ "$k" = bert ] && kaggle datasets status "$u/bangla-bias-ckpt" 2>&1 | grep -qi ready; then
        log "checkpoints already on Kaggle ($u), not re-uploading"; acc=""
    elif [ "$k" = bert ]; then
        rm -rf kaggle/ckpt_dataset; mkdir -p kaggle/ckpt_dataset
        cp -r models/banglabert-blp models/banglabert-cda-rel models/banglabert-cda-relgen kaggle/ckpt_dataset/
        log "upload BanglaBERT checkpoints ($u, ~1.3 GB)"; upload kaggle/ckpt_dataset "$u" bangla-bias-ckpt || { log "ckpt upload failed"; exit 1; }
        acc=""
    else
        acc="--accelerator NvidiaTeslaT4"
    fi
    python kaggle/make_patch_notebooks.py "$u" "$k" >/dev/null
    until out=$(cd kaggle && kaggle kernels push -p patch_$k $acc 2>&1); echo "$out" | grep -q "successfully pushed"; do
        echo "$out" | grep -q "session count" || { log "push failed $k: $out"; exit 1; }
        sleep 300
    done
    log "pushed $k on $u"
    sleep 30
done

for j in $JOBS; do
    k=${j%%:*}; rest=${j#*:}; u=${rest%%:*}; t=${rest#*:}
    export KAGGLE_API_TOKEN=$(tok "$t")
    while kaggle kernels status "$u/bangla-bias-flip-patch-$k" 2>&1 | grep -qE "RUNNING|QUEUED"; do sleep 120; done
    log "$(kaggle kernels status "$u/bangla-bias-flip-patch-$k" 2>&1)"
    rm -rf results/patch/$k
    kaggle kernels output "$u/bangla-bias-flip-patch-$k" -p results/patch/$k -o >/dev/null || log "download failed $k"
    log "$k: $(ls results/patch/$k/preds 2>/dev/null | wc -l) pred files, $(ls results/patch/$k/xai 2>/dev/null | wc -l) xai"
done
rm -rf kaggle/ckpt_dataset
log "all downloaded"
