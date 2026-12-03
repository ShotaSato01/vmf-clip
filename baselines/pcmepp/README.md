# PCME++ baseline (Appendix H)

PCME++ (Chun, *Improved Probabilistic Image-Text Representations*, ICLR 2024), fine-tuned from each
seed's CC3M OpenCLIP ViT-B/32 baseline with the **official fine-tuning recipe**, plus a budget control.

| | |
|---|---|
| Upstream | <https://github.com/naver-ai/pcmepp> |
| Commit | `8829c0d75b734e36c193b998b5963c1187fa59b2` (2024-05-26) |
| License | MIT, © NAVER Cloud Corp. (third-party notices in the upstream `NOTICE`) |
| Upstream code used | `pcmepp/criterions/pcmepp.py` (CSD loss), `pcmepp/modules/aggr/gpo.py` (GPO), `pcmepp/augmentation.py` (Mixup/CutMix) — imported **unmodified** |

## What is reused, what is ours

The official repository builds its towers on OpenAI CLIP and a COCO data pipeline, so it cannot load our
CC3M OpenCLIP checkpoints. We therefore do not patch it; instead `fetch_official.sh` copies the three
method files above verbatim into `./official/` (not distributed here), and our glue re-creates the rest
of the official CLIP-backbone model around the bundled, unmodified `Open_CLIP/` towers:

* `pcmepp_main.py` — PCME++ heads following the official `models/img_encoder.py`, `txt_encoder.py`,
  `datasets.py` and `configs/pcmepp.yaml`: one fresh uncertainty block branching before the last block
  of each tower, GPO-pooled mean / log σ² heads (1024-d), image and text size augmentation 0.2, MSDA
  (mixup 2, cutmix 2, `mix_batch_ratio` 0.25), CSD loss (init shift 5, negative scale 5, VIB 1e-4,
  smoothness α 0.1). Run as a script it trains PCME++ **from scratch** with our CLIP recipe — the attempt
  that collapsed / diverged / did not decrease its loss (Appendix H), kept for completeness.
* `pcmepp_finetune.py` — the Appendix H run. Official fine-tuning schedule: AdamP lr 5e-4, wd 1e-4,
  grad clip 2, fp32; layer-wise LR decay 0.7 with image / text backbone multipliers ×0.01 / ×0.1;
  image backbone frozen for 2 epochs, then loss warm-up over one epoch; LR ×0.1 from epoch 15; SWA from
  epoch 16 (the SWA model is evaluated). 25 COCO-sized epochs (591,753 pairs / 128 = 4,623 steps each),
  streamed from CC3M; towers initialized from `logs/openclip_vit_b32_cc3m_baseline_seed{S}`.
* `openclip_continue.py` — budget control: identical schedule, standard CLIP loss, no PCME++ component.
  Also evaluates itself (R@k, entropy / margin / top-1 AUROC).
* `eval_pcmepp.py` — evaluation under the paper's protocol.

## Setup

```bash
baselines/pcmepp/fetch_official.sh            # clones upstream, checks out 8829c0d, copies 3 files
# or: baselines/pcmepp/fetch_official.sh /path/to/existing/pcmepp/checkout
```

Extra dependency: `timm` (for `AdamP`; already in `requirements.txt`).

## Train (needs the three OpenCLIP baselines; one GPU per seed)

```bash
GPUS="0 1 2" baselines/pcmepp/train_pcmepp.sh             # PCME++ fine-tuning, ~17 h per seed
GPUS="0 1 2" CONTROL=1 baselines/pcmepp/train_pcmepp.sh   # budget control (CLIP loss), ~10 h per seed
```

Outputs under `outputs/prob_baselines/pcmepp/` (override with `VMF_CLIP_PROB_BASELINES_DIR`):
`finetune/seed{S}/final_swa.pt` and `openclip_continue/seed{S}/{final_swa.pt,eval.json}`.

## Evaluate

```bash
python baselines/pcmepp/eval_pcmepp.py                             # PCME++, seeds 0,1,2
python baselines/pcmepp/openclip_continue.py --seed 0 --eval-only  # re-score a control checkpoint
python reproduce/appendix_h_prob_baselines.py                      # Appendix H table
```

Retrieval: CSD (native) and cosine on the mean embeddings. Signals: official query uncertainty −Σσ²_q
("query σ"), pair −(Σσ²_q + Σσ²_c) ("pair σ"), top-1 score, margin, softmax entropy (scale 1 for CSD,
1/0.07 for cosine). Writes `pcmepp_{retrieval,confidence}_ep30.csv` and a summary.
