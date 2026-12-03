#!/bin/bash
# Appendix H, PCME++: fine-tune each seed's CC3M OpenCLIP baseline with the official PCME++ fine-tuning
# recipe (pcmepp_finetune.py) and, as the budget control, continue the same checkpoint with the same
# schedule but the standard CLIP loss (openclip_continue.py). One GPU per run.
#
# Usage (any directory):  GPUS="0 1 2" ./train_pcmepp.sh            # PCME++ fine-tuning, seeds 0/1/2
#                         GPUS="0 1 2" CONTROL=1 ./train_pcmepp.sh  # budget control (CLIP loss)
#   SEEDS    seeds to run (default "0 1 2"); GPUS: one GPU index per seed (default "0 1 2")
#   PYTHON   python interpreter (default: python); needs timm (AdamP) and webdataset
# Requires ./official/ (run ./fetch_official.sh once).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-python}"
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"
read -r -a GPU_LIST <<< "${GPUS:-0 1 2}"
if [ "${CONTROL:-0}" = 1 ]; then SCRIPT=openclip_continue.py; TAG=openclip_continue; else SCRIPT=pcmepp_finetune.py; TAG=finetune; fi
OUT="${VMF_CLIP_PROB_BASELINES_DIR:-$ROOT/outputs/prob_baselines}/pcmepp/$TAG"
mkdir -p "$OUT"
cd "$ROOT"
for i in "${!SEED_LIST[@]}"; do
  S=${SEED_LIST[$i]}; GPU=${GPU_LIST[$i]:-0}
  echo "[train_pcmepp] $SCRIPT seed=$S -> GPU $GPU (log $OUT/train_seed$S.log)"
  CUDA_VISIBLE_DEVICES=$GPU nohup "$PYTHON" "$HERE/$SCRIPT" --seed "$S" > "$OUT/train_seed$S.log" 2>&1 &
done
wait
