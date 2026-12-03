#!/usr/bin/env bash
# Train a single vMF-CLIP model (ViT-B/32, CC3M).
#
# Usage:
#   TARGET_CONFIDENCE=0.3 SEED=0 GPU=0 ./train_vmf_clip.sh
#
# Optional modality-specific concentration targets (defaults to the shared
# TARGET_CONFIDENCE when unset):
#   IMAGE_TARGET_CONFIDENCE=0.3 TEXT_TARGET_CONFIDENCE=0.5 ./train_vmf_clip.sh
#
# Environment variables:
#   TARGET_CONFIDENCE        shared c0 (default 0.3; the paper's main setting)
#   NORMTEMP                 set to 1 to train the Appendix-G NormTemp baseline
#                            (cosine logits scaled by relative norms; no vMF/PPK)
#   IMAGE_TARGET_CONFIDENCE  image-side c0 (optional)
#   TEXT_TARGET_CONFIDENCE   text-side c0 (optional)
#   SEED                     random seed (default 0)
#   GPU                      CUDA device index (default 0)
#   MODEL                    open_clip model name (default ViT-B-32;
#                            Appendix C: ViT-B-16 / ViT-L-14)
#   DATA_DIR                 directory containing the CC3M webdataset shards
#                            (default: <repo>/data/cc3m)
#   LOGS_DIR                 output directory for checkpoints/logs
#                            (default: <repo>/logs)
#   RUN_NAME                 run name (default derived from c0 and seed)
#   PYTHON                   python interpreter (default: python)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TARGET_CONFIDENCE="${TARGET_CONFIDENCE:-0.3}"
SEED="${SEED:-0}"
GPU="${GPU:-0}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/cc3m}"
LOGS_DIR="${LOGS_DIR:-${ROOT}/logs}"
PYTHON="${PYTHON:-python}"
# Backbone (Appendix C uses ViT-B-16 / ViT-L-14 with the same recipe).
# Run-name tags: ViT-B-32 -> vit_b32, ViT-B-16 -> vit_b16, ViT-L-14 -> vit_l14.
MODEL="${MODEL:-ViT-B-32}"
MODEL_TAG="$(echo "${MODEL}" | tr '[:upper:]' '[:lower:]' | sed -E 's/^vit-([bl])-([0-9]+)$/vit_\1\2/; s/-/_/g')"

C0_TAG="$(echo "${TARGET_CONFIDENCE}" | tr -d '.')"
if [[ -n "${IMAGE_TARGET_CONFIDENCE:-}" || -n "${TEXT_TARGET_CONFIDENCE:-}" ]]; then
    CI_TAG="$(echo "${IMAGE_TARGET_CONFIDENCE:-${TARGET_CONFIDENCE}}" | tr -d '.')"
    CT_TAG="$(echo "${TEXT_TARGET_CONFIDENCE:-${TARGET_CONFIDENCE}}" | tr -d '.')"
    DEFAULT_NAME="vmf_clip_${MODEL_TAG}_cc3m_ci${CI_TAG}_ct${CT_TAG}_seed${SEED}"
else
    DEFAULT_NAME="vmf_clip_${MODEL_TAG}_cc3m_c${C0_TAG}_seed${SEED}"
fi
if [[ -n "${NORMTEMP:-}" && "${NORMTEMP}" != "0" ]]; then
    DEFAULT_NAME="normtemp_${MODEL_TAG}_cc3m_c${C0_TAG}_seed${SEED}"
fi
RUN_NAME="${RUN_NAME:-${DEFAULT_NAME}}"

# The vMF-CLIP loss lives in the bundled fork (package vmf_clip, renamed from
# open_clip so a pip-installed open_clip can never shadow it).
export PYTHONPATH="${ROOT}/vMF_CLIP/src${PYTHONPATH:+:${PYTHONPATH}}"

EXTRA_ARGS=()
if [[ -n "${NORMTEMP:-}" && "${NORMTEMP}" != "0" ]]; then
    EXTRA_ARGS+=(--normtemp-baseline)
fi
if [[ -n "${IMAGE_TARGET_CONFIDENCE:-}" ]]; then
    EXTRA_ARGS+=(--image-target-confidence "${IMAGE_TARGET_CONFIDENCE}")
fi
if [[ -n "${TEXT_TARGET_CONFIDENCE:-}" ]]; then
    EXTRA_ARGS+=(--text-target-confidence "${TEXT_TARGET_CONFIDENCE}")
fi
# Optional experiment tracking, e.g. REPORT_TO=wandb WANDB_PROJECT=vmf-clip
if [[ -n "${REPORT_TO:-}" ]]; then
    EXTRA_ARGS+=(--report-to "${REPORT_TO}")
    if [[ -n "${WANDB_PROJECT:-}" ]]; then
        EXTRA_ARGS+=(--wandb-project-name "${WANDB_PROJECT}")
    fi
fi

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -m vmf_clip_train.main \
    --name "${RUN_NAME}" \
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
    --target-confidence "${TARGET_CONFIDENCE}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
