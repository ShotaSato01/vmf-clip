#!/usr/bin/env bash
# Train the standard OpenCLIP baselines used in the paper (ViT-B/32, CC3M,
# seeds 0/1/2, identical hyperparameters to vMF-CLIP).
#
# The baseline must be trained with STOCK open_clip (the standard cosine
# contrastive loss), not with the vMF-CLIP fork in vMF_CLIP/. The unmodified
# original open_clip tree of the same version is bundled at Open_CLIP/ and
# is used by default; OPEN_CLIP_ORIG_SRC can point elsewhere if desired.
#
# Usage:
#   GPUS="0 1 2" ./train_openclip_baseline_3seeds.sh
#
# Environment variables:
#   OPEN_CLIP_ORIG_SRC  src dir of an unmodified open_clip checkout
#                        (default: <repo>/Open_CLIP/src)
#   GPUS                 space-separated GPU indices, one per seed (default "0 1 2")
#   SEEDS                space-separated seeds to train (default "0 1 2")
#   MODEL                open_clip model name (default ViT-B-32;
#                        Appendix C: ViT-B-16 / ViT-L-14)
#   DATA_DIR             CC3M webdataset dir (default: <repo>/data/cc3m)
#   LOGS_DIR             output directory (default: <repo>/logs)
#   PYTHON               python interpreter (default: python)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${ROOT}/data/cc3m}"
LOGS_DIR="${LOGS_DIR:-${ROOT}/logs}"
PYTHON="${PYTHON:-python}"

OPEN_CLIP_ORIG_SRC="${OPEN_CLIP_ORIG_SRC:-${ROOT}/Open_CLIP/src}"
if grep -rq "target_confidence" "${OPEN_CLIP_ORIG_SRC}/open_clip/loss.py"; then
    echo "ERROR: ${OPEN_CLIP_ORIG_SRC} looks like the vMF-CLIP fork, not the original open_clip." >&2
    exit 1
fi

read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"

# Backbone (Appendix C uses ViT-B-16 / ViT-L-14, single seed via SEEDS="0").
MODEL="${MODEL:-ViT-B-32}"
MODEL_TAG="$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]' | sed -E 's/^vit-([bl])-([0-9]+)$/vit_\1\2/; s/-/_/g')"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"

PIDS=()
for SEED in "${SEED_LIST[@]}"; do
    GPU="${GPU_LIST[$SEED]:-0}"
    NAME="openclip_${MODEL_TAG}_cc3m_baseline_seed${SEED}"
    echo "[train_openclip_baseline_3seeds] seed=${SEED} -> GPU ${GPU}"
    CUDA_VISIBLE_DEVICES="${GPU}" \
        PYTHONPATH="${OPEN_CLIP_ORIG_SRC}${PYTHONPATH:+:${PYTHONPATH}}" \
        "${PYTHON}" -m open_clip_train.main \
        --name "${NAME}" \
        --logs "${LOGS_DIR}" \
        --save-frequency 1 \
        --zeroshot-frequency 1 \
        --train-data "${DATA_DIR}/cc3m-train-{0000..0575}.tar" \
        --val-data "${DATA_DIR}/cc3m-validation-{0000..0015}.tar" \
        --dataset-type webdataset \
        --train-num-samples 2905954 \
        --val-num-samples 13443 \
        --warmup 10000 \
        --batch-size 128 \
        --lr 5e-4 \
        --wd 0.1 \
        --epochs 30 \
        --workers 8 \
        --model "${MODEL}" \
        --seed "${SEED}" \
        > "train_${NAME}.log" 2>&1 &
    PIDS+=($!)
done

STATUS=0
for PID in "${PIDS[@]}"; do
    wait "${PID}" || STATUS=1
done
exit "${STATUS}"
