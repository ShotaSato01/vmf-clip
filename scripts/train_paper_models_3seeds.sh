#!/usr/bin/env bash
# Train the three vMF-CLIP models used in the paper's main experiments:
# c0 = 0.3, seeds 0/1/2 (ViT-B/32, CC3M, 30 epochs).
#
# Each seed is launched on its own GPU, in parallel.
#
# Usage:
#   GPUS="0 1 2" ./train_paper_models_3seeds.sh
#
# Environment variables (forwarded to train_vmf_clip.sh):
#   GPUS      space-separated GPU indices, one per seed (default "0 1 2")
#   DATA_DIR, LOGS_DIR, PYTHON, REPORT_TO, WANDB_PROJECT

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"

PIDS=()
for SEED in 0 1 2; do
    GPU="${GPU_LIST[$SEED]:-0}"
    echo "[train_paper_models_3seeds] seed=${SEED} -> GPU ${GPU}"
    TARGET_CONFIDENCE=0.3 SEED="${SEED}" GPU="${GPU}" \
        "${HERE}/train_vmf_clip.sh" \
        > "train_vmf_clip_c03_seed${SEED}.log" 2>&1 &
    PIDS+=($!)
done

STATUS=0
for PID in "${PIDS[@]}"; do
    wait "${PID}" || STATUS=1
done
exit "${STATUS}"
