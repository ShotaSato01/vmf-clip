#!/usr/bin/env bash
# Train the modality-specific concentration grid: one vMF-CLIP model per
# (image c0, text c0) pair with each value in {0.1, 0.3, 0.5, 0.7, 0.9}
# (25 configs, ViT-B/32, CC3M, seed 0).
#
# This grid is used to explore how the image-side and text-side operating
# points c0_img / c0_txt affect retrieval and the reliability signal.
#
# Usage:
#   GPUS="4 5 6 7" MAX_PARALLEL=4 ./train_ci_ct_grid.sh
#
# Environment variables (forwarded to train_vmf_clip.sh):
#   GPUS          space-separated GPU indices to round-robin over (default "0")
#   MAX_PARALLEL  concurrent trainings (default = number of GPUs)
#   GRID_VALUES   c0 values on each axis (default "0.1 0.3 0.5 0.7 0.9")
#   SEED, DATA_DIR, LOGS_DIR, PYTHON, REPORT_TO, WANDB_PROJECT

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
read -r -a GPU_LIST <<< "${GPUS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-${#GPU_LIST[@]}}"
GRID_VALUES="${GRID_VALUES:-0.1 0.3 0.5 0.7 0.9}"

IDX=0
for CI in ${GRID_VALUES}; do
    for CT in ${GRID_VALUES}; do
        GPU="${GPU_LIST[$((IDX % ${#GPU_LIST[@]}))]}"
        CI_TAG="$(echo "${CI}" | tr -d '.')"
        CT_TAG="$(echo "${CT}" | tr -d '.')"
        echo "[train_ci_ct_grid] ci=${CI} ct=${CT} -> GPU ${GPU}"
        IMAGE_TARGET_CONFIDENCE="${CI}" TEXT_TARGET_CONFIDENCE="${CT}" \
            GPU="${GPU}" SEED="${SEED:-0}" \
            "${HERE}/train_vmf_clip.sh" \
            > "train_vmf_clip_ci${CI_TAG}_ct${CT_TAG}.log" 2>&1 &
        IDX=$((IDX + 1))
        while [[ "$(jobs -rp | wc -l)" -ge "${MAX_PARALLEL}" ]]; do
            sleep 60
        done
    done
done
wait
