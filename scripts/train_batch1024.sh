#!/usr/bin/env bash
# Appendix C "Large-Batch Training": batch-1024 runs of vMF-CLIP and the OpenCLIP baseline
# (ViT-B/32, CC3M, seed 0, 30 epochs). Same recipe as the paper models except
#   batch size 1024 and warmup 1,250 steps (= the 10,000 x 128 warmup samples of the main runs),
#   learning rate either unchanged (5e-4) or scaled by sqrt(8) (1.4e-3), identical for both models.
# One run per GPU; the paper's runs each used a single 48 GB GPU with bf16 AMP.
# Evaluate afterwards with: python reproduce/appendix_c_batch1024.py
#
# Usage:
#   GPUS="0 1 2 3" ./train_batch1024.sh                 # all four runs in parallel
#   LRS="1.4e-3" MODELS="vmf_clip" GPUS="0" ./train_batch1024.sh
#
# Environment variables:
#   MODELS              subset of "vmf_clip openclip" (default both)
#   LRS                 subset of "5e-4 1.4e-3" (default both)
#   GPUS                GPU indices, one per run, assigned in the order
#                       (lr, model) = (5e-4, vmf_clip), (5e-4, openclip), (1.4e-3, vmf_clip), ...
#                       (default "0 1 2 3")
#   SEED                random seed (default 0)
#   OPEN_CLIP_ORIG_SRC  src dir of the unmodified open_clip for the baseline
#                       (default: <repo>/Open_CLIP/src)
#   DATA_DIR            CC3M webdataset dir (default: <repo>/data/cc3m)
#   LOGS_DIR            output directory (default: <repo>/logs)
#   PYTHON              python interpreter (default: python)
#
# Run names (what reproduce/appendix_c_batch1024.py expects):
#   vmf_clip_vit_b32_cc3m_c03_bs1024_seed0          openclip_vit_b32_cc3m_bs1024_seed0
#   vmf_clip_vit_b32_cc3m_c03_bs1024_lr1.4e-3_seed0 openclip_vit_b32_cc3m_bs1024_lr1.4e-3_seed0

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${ROOT}/data/cc3m}"
LOGS_DIR="${LOGS_DIR:-${ROOT}/logs}"
PYTHON="${PYTHON:-python}"
SEED="${SEED:-0}"
read -r -a MODEL_LIST <<< "${MODELS:-vmf_clip openclip}"
read -r -a LR_LIST <<< "${LRS:-5e-4 1.4e-3}"
read -r -a GPU_LIST <<< "${GPUS:-0 1 2 3}"

OPEN_CLIP_ORIG_SRC="${OPEN_CLIP_ORIG_SRC:-${ROOT}/Open_CLIP/src}"
if grep -rq "target_confidence" "${OPEN_CLIP_ORIG_SRC}/open_clip/loss.py"; then
    echo "ERROR: ${OPEN_CLIP_ORIG_SRC} looks like the vMF-CLIP fork, not the original open_clip." >&2
    exit 1
fi

COMMON=(
    --logs "${LOGS_DIR}"
    --save-frequency 5
    --zeroshot-frequency 0
    --train-data "${DATA_DIR}/cc3m-train-{0000..0575}.tar"
    --val-data "${DATA_DIR}/cc3m-validation-{0000..0015}.tar"
    --dataset-type webdataset
    --train-num-samples 2905954
    --val-num-samples 13443
    --warmup 1250
    --batch-size 1024
    --wd 0.1
    --epochs 30
    --workers 8
    --model ViT-B-32
    --seed "${SEED}"
    --precision amp_bf16
)

PIDS=()
I=0
for LR in "${LR_LIST[@]}"; do
    case "${LR}" in
        5e-4) LR_TAG="" ;;
        1.4e-3) LR_TAG="_lr1.4e-3" ;;
        *) echo "ERROR: LRS must be a subset of '5e-4 1.4e-3' (got ${LR})" >&2; exit 1 ;;
    esac
    for M in "${MODEL_LIST[@]}"; do
        GPU="${GPU_LIST[$I]:-${GPU_LIST[0]}}"
        I=$((I + 1))
        case "${M}" in
            vmf_clip)
                NAME="vmf_clip_vit_b32_cc3m_c03_bs1024${LR_TAG}_seed${SEED}"
                SRC="${ROOT}/vMF_CLIP/src"; MODULE=vmf_clip_train.main
                EXTRA=(--target-confidence 0.3) ;;
            openclip)
                NAME="openclip_vit_b32_cc3m_bs1024${LR_TAG}_seed${SEED}"
                SRC="${OPEN_CLIP_ORIG_SRC}"; MODULE=open_clip_train.main
                EXTRA=() ;;
            *) echo "ERROR: MODELS must be a subset of 'vmf_clip openclip' (got ${M})" >&2; exit 1 ;;
        esac
        echo "[train_batch1024] ${NAME} (lr ${LR}) -> GPU ${GPU}"
        CUDA_VISIBLE_DEVICES="${GPU}" \
            PYTHONPATH="${SRC}${PYTHONPATH:+:${PYTHONPATH}}" \
            "${PYTHON}" -m "${MODULE}" \
            --name "${NAME}" \
            --lr "${LR}" \
            "${COMMON[@]}" \
            ${EXTRA[@]+"${EXTRA[@]}"} \
            > "train_${NAME}.log" 2>&1 &
        PIDS+=($!)
    done
done

STATUS=0
for PID in "${PIDS[@]}"; do
    wait "${PID}" || STATUS=1
done
exit "${STATUS}"
