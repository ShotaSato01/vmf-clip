# Reproducing the paper: full reference

English | [日本語](README.ja.md)

This page lists every training run and every script behind the paper and its
appendix. The top-level [README](../README.md) covers installation, data and
the main-paper tables and figures. Training commands (between `cd scripts` and `cd ..`)
run in `scripts/`; everything else runs from the repository root.

## Training

All runs use CC3M, AdamW, lr 5e-4, weight decay 0.1, batch 128, cosine
schedule, 10,000 warmup steps, 30 epochs and one GPU per run, unless noted.
ViT-B/32 unless `MODEL` is set. The launchers save a checkpoint every epoch
(`--save-frequency 1`), which Appendix F needs.

```bash
cd scripts

# main paper: vMF-CLIP (c0 = 0.3) and the OpenCLIP baseline, seeds 0/1/2
./train_paper_models_3seeds.sh
./train_openclip_baseline_3seeds.sh

# Table 1 / Appendix C: larger backbones (one seed each)
MODEL=ViT-B-16 TARGET_CONFIDENCE=0.3 SEED=0 ./train_vmf_clip.sh
MODEL=ViT-B-16 SEEDS="0" ./train_openclip_baseline_3seeds.sh
MODEL=ViT-L-14 TARGET_CONFIDENCE=0.3 SEED=0 ./train_vmf_clip.sh
MODEL=ViT-L-14 SEEDS="0" ./train_openclip_baseline_3seeds.sh

# Figure 4 / Appendix D: 5x5 sweep of (c_i, c_t) in {0.1,0.3,0.5,0.7,0.9}^2
./train_ci_ct_grid.sh

# Table 1 / Appendix G: NormTemp baseline (norm-scaled cosine, seeds 0/1/2)
NORMTEMP=1 SEED=0 ./train_vmf_clip.sh
NORMTEMP=1 SEED=1 ./train_vmf_clip.sh
NORMTEMP=1 SEED=2 ./train_vmf_clip.sh

# Appendix C: batch 1024 (seed 0; lr 5e-4 and 1.4e-3, both models)
./train_batch1024.sh

cd ..
```

The probabilistic baselines of Appendix H (ProLIP, PCME++, ProbVLM) have their
own launchers; see [baselines/README.md](../baselines/README.md).

Run names: `vmf_clip_vit_b32_cc3m_c03_seed{S}`,
`openclip_vit_b32_cc3m_baseline_seed{S}`, `vmf_clip_vit_b16_cc3m_c03_seed0`,
`vmf_clip_vit_b32_cc3m_ciXX_ctYY_seed0`, `normtemp_vit_b32_cc3m_c03_seed{S}`,
etc. The evaluation scripts assume these names; every path can be overridden
with the environment variables below.

**OpenCLIP baseline.** It must be trained with the unmodified open_clip in
`Open_CLIP/` (the launcher does this by default), because the fork's loss is
the PPK objective. For evaluation both kinds of checkpoints are loaded through
the fork; the architecture is identical.

**Figure 2 / Appendix A checkpoint.** `reproduce/figure2.py` and
`reproduce/appendix_a.py` use a single OpenCLIP run,
`logs/Open_CLIP_shared_baseline/checkpoints/epoch_30.pt`. It is an
independent run of the same baseline recipe (seed 0) trained before the
three-seed protocol. GPU training is not bit-deterministic, so retraining
reproduces its statistics but not the identical weights.

## Shared preparation

```bash
python reproduce/prepare.py
```

This builds the embedding cache, the calibration anchors and the benchmark
CSVs, and skips any step whose output already exists.

**Calibration.** At evaluation, the reference norm n̄ (hence every κ) is
fixed per seed and modality to its mean over 12,000 held-out CC3M validation
pairs, computed once with the frozen encoders. No test-set statistic enters
any reported result. `prepare.py` writes these anchors to
`results/calibration/cc3m_norms_{openclip,vmf}_seed{N}.json`. `train_calib` in
file and directory names refers to this convention. The same scripts also
evaluate per-evaluation-set calibration (`calib_source = eval`) for the
paper's robustness statement.

## Scripts

Scripts with a heavy compute stage cache their outputs and skip it on the
next run (`--force` recomputes).

### Main paper

| Artifact | Script |
|---|---|
| Table 1 (retrieval and concentration controls) | `table1.py`; NormTemp row: `appendix_g.py`; ViT-B/16 and ViT-L/14 blocks: `appendix_c.py` |
| Table 2 (per-dataset R@10, Δ with 95% CI) | `table2_per_dataset.py` |
| Table 3 (top-1 verification AUROC) | `table3.py` |
| Table 4 (modality-wise decomposition) | `table4.py` |
| Figure 1 | hand-drawn, no script |
| Figure 2 (lowest-/highest-norm Failure@10 examples) | `figure2.py` |
| Figure 3 (κ → η̄_q → H → R@10 chain; checks dH/dη̄_q < 0 per query) | `figure3.py` |
| Figure 4 (c0 sweep, ΔR@10 from OpenCLIP) | `figure4.py` (uses the Appendix D grid) |

### Appendix

| Section | Result | Script | Needs |
|---|---|---|---|
| A | Failure severity by norm decile | `appendix_a.py` | Figure 2 checkpoint |
| A | Norm equivalence and probes | `appendix_a_probes.py` | cache |
| A | Concentration and realized dispersion | `appendix_a_dispersion.py [--skip-aug]` | GPU for the augmentation stage |
| B | Table of r_d(κ(c0)) + realized-similarity check | `appendix_b.py [--run-extremes]` | cache |
| B | Interventions on retrieval entropy (λ sweep) | `appendix_b_entropy_interventions.py` | cache |
| C | ViT-B/16, ViT-L/14 | `appendix_c.py --openclip-ckpt ... --vmf-ckpt ... --tag vit_b16` | backbone runs |
| C | Zero-shot classification | `appendix_c_zeroshot.py` | GPU; datasets are downloaded by torchvision |
| C | Large-batch training | `appendix_c_batch1024.py` | batch-1024 runs |
| D | c_i × c_t sweep (heatmap, regime analysis) | `appendix_d.py [--run-grid]` | sweep runs |
| E | Per-dataset R@1/5/10 and verification tables | `appendix_e.py` | cache |
| E | Statistical significance (paired bootstrap) | `table2_per_dataset.py` | cache |
| F | Temperature during training | `appendix_f.py` | per-epoch checkpoints |
| F | Training dynamics by concentration (table + figure) | `appendix_f_dynamics.py` | per-epoch checkpoints; run `appendix_h_calibration.py` first for the reliability panels |
| G | NormTemp baseline | `appendix_g.py` | NormTemp runs |
| H | Incremental value of pair η | `appendix_h.py` | cache |
| H | Probabilistic baselines | `appendix_h_prob_baselines.py` | results of [baselines/](../baselines/README.md) |
| H | MC Dropout on vMF-CLIP | `appendix_h_mcdropout_vmf.py` | GPU, about 25 min per seed |
| H | Calibration and selective prediction | `appendix_h_calibration.py` | cache |
| H | Error decomposition | `appendix_h_error_decomposition.py` | cache |

"cache" means the outputs of `prepare.py`; such scripts run on CPU.

## Paper ↔ code map

| Paper | Code |
|---|---|
| pre-normalized norm n | `vMF_CLIP/src/vmf_clip/model.py`: `out_dict["image_norm"/"text_norm"]` |
| c = c0·r/(c0·r+(1−c0)), r = n/n̄ | `loss.py: norm_to_confidence`, in the equivalent form c = n/(n+β) with β = n̄(1−c0)/c0; n̄ is an EMA of the batch-mean norm in training and the frozen CC3M mean at evaluation |
| κ = c(d−c²)/(1−c²) | `loss.py: confidence_to_kappa`; evaluation: `lib/table1_ablation.py: norm_to_kappa` |
| log C_d(κ) approximation | `loss.py: log_c_vmf_approx` |
| PPK score | `loss.py: ppk_vmf_logits` |
| contrastive objective | `loss.py: ClipLoss.forward` |
| pair sensitivity η | `lib/train_calib/recompute_train_calib_from_cache.py: pair_eta_approx` |
| Φ | `lib/table2_confidence_core.py: pair_phi` + `lib/rfunc.py` |
| entropy derivative sign check | `reproduce/figure3.py` |

Training flags added to `vmf_clip_train/params.py`: `--target-confidence`
(c0, default 0.3), `--image-target-confidence` / `--text-target-confidence`
(sweep), `--beta-ema-decay` (0.99), `--kappa-max` (1e4).

## The open_clip fork

`vMF_CLIP/` is a fork of
[mlfoundations/open_clip](https://github.com/mlfoundations/open_clip)
(`main`, `4.0.0.dev0`) trimmed to `src/` and `LICENSE`. The packages are
renamed `open_clip` → `vmf_clip` and `open_clip_train` → `vmf_clip_train` so
that a pip-installed `open_clip` cannot shadow them. Apart from import lines,
exactly five files differ from upstream:
`src/vmf_clip/{loss.py, model.py, factory.py, task/clip_task.py}` and
`src/vmf_clip_train/params.py`. To check:

```bash
R='^[[:space:]]*\(from\|import\) '
diff -rq -I "$R" Open_CLIP/src/open_clip       vMF_CLIP/src/vmf_clip
diff -rq -I "$R" Open_CLIP/src/open_clip_train vMF_CLIP/src/vmf_clip_train
```

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `VMF_CLIP_DATA_ROOT` | dataset root | `<repo>/data` |
| `VMF_CLIP_RESULTS_DIR` | outputs of the train-calib scripts | `<repo>/outputs/train_calib` |
| `VMF_CLIP_FIGURES_DIR` | figure outputs | `<repo>/outputs/figures` |
| `VMF_CLIP_CACHE_DIR` | embedding cache | `<repo>/outputs/table2_confidence/embedding_cache` |
| `VMF_CLIP_SEED_CKPT` | vMF-CLIP checkpoint template (`{seed}`) | `<repo>/logs/vmf_clip_vit_b32_cc3m_c03_seed{seed}/checkpoints/epoch_30.pt` |
| `VMF_CLIP_OPENCLIP_SEED_CKPT` | OpenCLIP checkpoint template (`{seed}`) | `<repo>/logs/openclip_vit_b32_cc3m_baseline_seed{seed}/checkpoints/epoch_30.pt` |
| `VMF_CLIP_OPENCLIP_CKPT` | checkpoint for `figure2.py` (`appendix_a.py`: `--model-path`) | `<repo>/logs/Open_CLIP_shared_baseline/checkpoints/epoch_30.pt` |
| `VMF_CLIP_NORMTEMP_SEED_CKPT` | NormTemp checkpoint template | `<repo>/logs/normtemp_vit_b32_cc3m_c03_seed{seed}/checkpoints/epoch_30.pt` |
| `VMF_CLIP_SEED_RUN` / `VMF_CLIP_OPENCLIP_SEED_RUN` | run directories with per-epoch checkpoints (Appendix F) | `<repo>/logs/<default run names>` |
| `VMF_CLIP_BS1024_LOGS_DIR` | logs directory of the batch-1024 runs | `<repo>/logs` |
| `VMF_CLIP_RELIABILITY_CSV` | reliability bins for `appendix_f_dynamics.py` | output of `appendix_h_calibration.py` |
| `VMF_CLIP_PROB_BASELINES_DIR` | results of the probabilistic baselines | `<repo>/outputs/prob_baselines` |
| `VMF_CLIP_PROLIP_SEED_CKPT` | ProLIP checkpoint template | see `baselines/prolip/README.md` |
| `VMF_CLIP_DEVICE` | device for the baseline scripts | `cuda` if available |
| `VMF_CLIP_C0` | evaluation-time c0 where configurable | `0.3` |
| `DATA_DIR`, `LOGS_DIR`, `GPUS`, `SEED`, `MODEL`, ... | training launcher options | see the script headers |
