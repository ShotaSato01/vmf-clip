#!/bin/bash
# ProLIP (Chun et al., ICLR'25) with the OFFICIAL code (github.com/naver-ai/prolip @ 59f6324), trained under
# the paper's protocol: CC3M, ViT-B/32, 30 epochs, batch 128, single GPU.
#
# The only change to the official repository is prolip_vit_b32_config.patch, which adds
# src/prolip/model_configs/ViT-B-32-ProLIP.json = the official ViT-B-16-ProLIP.json with the backbone
# dimensions of our OpenCLIP ViT-B/32 (patch 32, embed 512, text width 512 / 8 heads). The tokenizer
# (official SigLIP T5, context 64) and all ProLIP loss / optimizer / augmentation flags below are copied from
# the official pre-training script scripts/prolip_datacomp_1_28B_32h100.sh; only data, number of samples,
# epochs, batch size and the evaluation / checkpoint-housekeeping flags differ.
#
# Usage (any directory):  PROLIP_SRC=/path/to/prolip SEED=0 GPU=0 ./train_prolip.sh [extra prolip_train args]
#   PROLIP_SRC   patched checkout of naver-ai/prolip (required)
#   PYTHON       interpreter of the ProLIP environment (default: python)
#   LOGS_DIR     output directory (default: <repo>/logs)
# Checkpoints: <repo>/logs/prolip_vit_b32_cc3m_seed$SEED/checkpoints/epoch_{5,10,...,30}.pt
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
: "${PROLIP_SRC:?set PROLIP_SRC to the patched naver-ai/prolip checkout}"
SEED="${SEED:-0}"; GPU="${GPU:-0}"; PYTHON="${PYTHON:-python}"
DATA="${VMF_CLIP_DATA_ROOT:-$ROOT/data}/cc3m"
LOGS="${LOGS_DIR:-$ROOT/logs}"
mkdir -p "$LOGS"
test -f "$PROLIP_SRC/src/prolip/model_configs/ViT-B-32-ProLIP.json" || {
  echo "ViT-B-32-ProLIP.json missing: apply $HERE/prolip_vit_b32_config.patch to $PROLIP_SRC" >&2; exit 1; }

CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$PROLIP_SRC/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m prolip_train.main \
    --train-data "$DATA/cc3m-train-{0000..0575}.tar" \
    --train-num-samples 2905954 \
    --aug-cfg scale='(0.8, 1.0)' color_jitter='(0.32, 0.32, 0.32, 0.08)' color_jitter_prob=0.8 gray_scale_prob=0.2 \
    --beta1 0.9 \
    --beta2 0.95 \
    --epochs 30 \
    --batch-size 128 \
    --zeroshot-frequency 0 \
    --save-frequency 5 \
    --dataset-type webdataset \
    --model ViT-B-32-ProLIP \
    --precision amp_bf16 \
    --workers 8 \
    --prolip-logs "$LOGS" \
    --name "prolip_vit_b32_cc3m_seed$SEED" \
    --seed "$SEED" \
    --accum-freq 1 \
    --ppcl-lambda 1.0 \
    --vib-beta 0.0001 \
    --inclusion-alpha 0.0000001 \
    --inclusion-alpha-occ 0.001 \
    --drop-ratio 0.125 \
    --drop-prob 0.75 \
    --prolip "$@"
