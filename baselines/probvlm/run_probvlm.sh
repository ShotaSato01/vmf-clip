#!/bin/bash
# Appendix H, ProbVLM (stabilized): for each seed, encode the 512k-pair CC3M subset with the frozen OpenCLIP
# baseline, then train + evaluate the stabilized adapter (NLL weight 1, cross-modal weight 1e-4, 60k steps).
# Sequential on one GPU (each seed: ~5 min encoding, ~15 min training + evaluation).
#
# Usage (any directory):  GPU=0 ./run_probvlm.sh      SEEDS (default "0 1 2"), PYTHON (default python)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PYTHON="${PYTHON:-python}"
OUT="${VMF_CLIP_PROB_BASELINES_DIR:-$ROOT/outputs/prob_baselines}/probvlm"
mkdir -p "$OUT"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
for S in ${SEEDS:-0 1 2}; do
  "$PYTHON" "$HERE/encode_cc3m_embeddings.py" --seed "$S" > "$OUT/encode_seed$S.log" 2>&1
  "$PYTHON" "$HERE/train_eval_probvlm_stable.py" --seed "$S" --steps 60000 --variants stable_nll1_cross1e-4 \
      > "$OUT/final_seed$S.log" 2>&1
done
