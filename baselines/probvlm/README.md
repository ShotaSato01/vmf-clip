# ProbVLM baseline (Appendix H)

ProbVLM (Upadhyay et al., *ProbVLM: Probabilistic Adapter for Frozen Vision-Language Models*, ICCV 2023):
a post-hoc adapter on frozen embeddings, here on each seed's CC3M OpenCLIP ViT-B/32 baseline. Its means
reproduce the input embeddings (cosine 0.9999), so its retrieval equals OpenCLIP cosine.

| | |
|---|---|
| Upstream | <https://github.com/ExplainableML/ProbVLM> |
| Commit | `cb69f28b1ab23142a1c671e004b09b5cb5d8a204` (2023-12-21) |
| License | MIT, © 2023 EML Tübingen |
| Upstream code used | only by `official_check/` (verbatim extracts generated locally, not distributed) |

## Files

* `encode_cc3m_embeddings.py` — encodes a 512k-pair CC3M training subset (every 3rd shard) and 12k
  validation pairs with the frozen OpenCLIP baseline (unit-norm, fp16).
* `train_eval_probvlm_stable.py` — **the Appendix H model**. Adapter = `lib/table2_confidence_core.ProbVLMAdapter`
  (the official `BayesCap_for_CLIP` layout, hidden 256), with the one stabilizing change described below;
  trains on the cached embeddings and scores OpenCLIP-cosine top-1 verification AUROC on COCO / Flickr30k /
  WIT-EN. `--eval-only --adapter <pt>` re-scores a trained adapter.
* `run_probvlm.sh` — encode + train + evaluate, seeds 0/1/2.
* `official_check/` — the official code in its own setting and ours, showing the degeneration
  (`extract_official.py`, `encode_openai_coco.py`, `run_official_probvlm.py`).

## Why "stabilized", and what is changed

In the official design the α/β heads end in ReLU; in up to 12% of dimensions they die at exactly 0
(fraction measured on ReLU-head adapters of the same layout), the generalized-Gaussian variance
α²Γ(3/β)/Γ(1/β) of those dimensions explodes to a sample-independent constant, and the aggregated
uncertainty is near chance — with the official code in our setting (CC3M, three seeds: aleatoric AUROC
0.495–0.500) and in its own (COCO on OpenAI CLIP: 0.395 / 0.500); see `official_check/`.

The only architectural change:

```
inv_alpha = softplus(.) + 1e-3        beta = 0.1 + softplus(.)      # final ReLU of both heads -> identity
```

with the generalized-Gaussian NLL and log-variance computed in closed form at these floors; trunk and mean
head are unchanged. Paper setting (`--variants stable_nll1_cross1e-4`): L1 weight 1, NLL weight 1,
cross-modal weight 1e-4, Adam lr 8e-5 with cosine decay, batch 256, 60k steps, 15 MC-dropout passes
(p = 0.3) at evaluation. Signals: per-dimension variance averaged over dimensions ("aleatoric"),
MC-dropout variance of the mean ("epistemic"); "pair" = query + selected top-1 candidate.

## Run (one GPU; ~20 min per seed)

```bash
GPU=0 baselines/probvlm/run_probvlm.sh
python reproduce/appendix_h_prob_baselines.py
```

Evaluation embeddings are taken from the shared cache of `reproduce/prepare.py`
(`VMF_CLIP_CACHE_DIR`, default `outputs/table2_confidence/embedding_cache`) and encoded if missing.
Outputs: `outputs/prob_baselines/probvlm/stable_auroc_seed{S}_steps60000.csv` and the adapters.
MC-dropout masks are random, so re-scoring an adapter reproduces the aleatoric AUROCs to ~1e-3 and the
epistemic ones to ~5e-3 (dataset averages).

## Official-code degeneration check (optional)

```bash
git clone https://github.com/ExplainableML/ProbVLM.git && git -C ProbVLM checkout cb69f28b1ab23142a1c671e004b09b5cb5d8a204
python baselines/probvlm/official_check/extract_official.py ProbVLM     # -> official_check/probvlm_official.py
# ours: frozen CC3M OpenCLIP, 512k-pair subset (needs encode_cc3m_embeddings.py outputs)
python baselines/probvlm/official_check/run_official_probvlm.py --setting cc3m
# official setting: frozen OpenAI CLIP ViT-B/32, COCO train2017 -> COCO val2017 (needs data/coco/train2017)
python baselines/probvlm/official_check/encode_openai_coco.py
python baselines/probvlm/official_check/run_official_probvlm.py --setting openai_coco
```

`extract_official.py` copies ten classes / functions (adapter, loss, `train_ProbVLM`, uncertainty helpers)
unchanged out of the official `src/` (whose modules import `clip` / LAVIS at import time). The run uses
the official `train_ProbVLM` with its default arguments (100 epochs, T1 = 1, T2 = 5e-2, cross-modal 1e-4)
and the official uncertainty aggregation; only the data plumbing (precomputed features, a stub `CLIP_Net`)
is ours. Outputs `official_{setting}_auroc.csv`; the `query_au` rows give the numbers quoted above.
