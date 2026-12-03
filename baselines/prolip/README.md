# ProLIP baseline (Appendix H)

ProLIP (Chun et al., *Probabilistic Language-Image Pre-Training*, ICLR 2025), trained from scratch
with its **official code** under our protocol (CC3M, ViT-B/32, 30 epochs, batch 128, single GPU, seeds 0/1/2).

| | |
|---|---|
| Upstream | <https://github.com/naver-ai/prolip> |
| Commit | `59f632451dc9608d7afa35e583292a2532f12657` (2025-08-15) |
| License | MIT, © NAVER Cloud Corp. (third-party notices in the upstream `NOTICE`) |
| Our change | `prolip_vit_b32_config.patch` — adds one file, nothing else is modified |

## What is changed

* **Code**: `prolip_vit_b32_config.patch` adds `src/prolip/model_configs/ViT-B-32-ProLIP.json`, a copy
  of the official `ViT-B-16-ProLIP.json` with our ViT-B/32 backbone dimensions: `patch_size` 32,
  `embed_dim` 512, text `width` 512 / `heads` 8. Everything else (SigLIP T5 tokenizer with context 64,
  uncertainty tokens, `init_unc_bias`, `init_logit_bias`) is the official config.
* **Launch flags** (`train_prolip.sh`): copied from the official
  `scripts/prolip_datacomp_1_28B_32h100.sh` (augmentation, β1/β2, `--ppcl-lambda`, `--vib-beta`,
  `--inclusion-alpha(-occ)`, `--drop-ratio`, `--drop-prob`, `--prolip`, `amp_bf16`), except
  data (`cc3m-train-{0000..0575}.tar`, 2,905,954 samples, not resampled), `--epochs 30`,
  `--batch-size 128`, single process instead of 32 GPUs, `--model ViT-B-32-ProLIP`, and the dropped
  ImageNet / COCO zero-shot evaluation and checkpoint-deletion flags.

ProLIP is trained with its own recipe (sigmoid loss, own tokenizer, stronger augmentation), so its
retrieval accuracy is not attributable to the probabilistic modeling alone (Appendix H).

## Setup

```bash
git clone https://github.com/naver-ai/prolip.git && cd prolip
git checkout 59f632451dc9608d7afa35e583292a2532f12657
git apply /path/to/vmf-clip/baselines/prolip/prolip_vit_b32_config.patch
export PROLIP_SRC=$PWD
```

Environment: the release environment (`requirements.txt`) plus ProLIP's
`requirements-training.txt`, with **`transformers==4.46.3`** (the official tokenizer wrapper calls
`batch_encode_plus`, removed in transformers 5) and `eccv_caption` (imported by the official eval module).
A separate virtualenv is simplest.

## Train (per seed, ~31 h on one RTX 6000 Ada)

```bash
PROLIP_SRC=... SEED=0 GPU=0 baselines/prolip/train_prolip.sh
PROLIP_SRC=... SEED=1 GPU=1 baselines/prolip/train_prolip.sh
PROLIP_SRC=... SEED=2 GPU=2 baselines/prolip/train_prolip.sh
```

Checkpoints: `logs/prolip_vit_b32_cc3m_seed{S}/checkpoints/epoch_{5,…,30}.pt`
(override the directory with `LOGS_DIR`, the evaluation template with `VMF_CLIP_PROLIP_SEED_CKPT`).

## Evaluate

```bash
PYTHONPATH=$PROLIP_SRC/src python baselines/prolip/eval_prolip.py --epoch 30
```

Scores the COCO / Flickr30k / WIT-EN pools of the paper with `lib/` (same records, ground truth and AUROC as
Tables 1–2). Retrieval: cosine on the mean embeddings (official retrieval) and the native PPCL score.
Signals: official query uncertainty −Σexp(std_q) ("query σ"), pair −(Σexp(std_q)+Σexp(std_c)) ("pair σ"),
top-1 score, margin, softmax entropy at the trained logit scale. Writes
`outputs/prob_baselines/prolip/prolip_{retrieval,confidence}_ep30.csv` and a summary; the Appendix H
table is printed by `python reproduce/appendix_h_prob_baselines.py`.
