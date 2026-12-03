# vMF-CLIP: Learning Hyperspherical Concentrations through Feature Norms

English | [日本語](README.ja.md)

Code release for the paper *"vMF-CLIP: Learning Hyperspherical Concentrations
through Feature Norms"* (AAAI 2027) by Shota Sato, Hajime Kiyama,
Tosho Hirasawa, and Mamoru Komachi.

vMF-CLIP represents each image and text embedding as a von Mises–Fisher (vMF)
distribution on the unit hypersphere: the L2-normalized feature direction is
the mean direction, and the pre-normalized feature norm, which standard CLIP
discards, is mapped to the concentration κ. Image–text pairs are scored with
the probability product kernel (PPK) between the two vMF densities, and the
model is trained with a CLIP-style bidirectional contrastive loss over the
log-PPK scores. The learned concentrations act as pair-specific inverse
temperatures: they modulate hard-negative gradients during training and
sharpen the retrieval distribution at inference.

## Repository layout

```
vmf-clip/
├── vMF_CLIP/     # open_clip fork with the vMF-CLIP objective (package renamed to vmf_clip)
├── Open_CLIP/    # unmodified open_clip, used to train the OpenCLIP baseline
├── scripts/      # training launchers + WIT-EN pool builder
├── reproduce/    # one script per paper table / figure / appendix result (see reproduce/README.md)
├── baselines/    # ProLIP, PCME++, ProbVLM under our protocol (Appendix H)
├── lib/          # internal library used by reproduce/
├── data/         # datasets go here (see data/README.md)
├── results/      # small bundled result files (c0 sweep, etc.)
├── logs/         # training runs (checkpoints)
└── outputs/      # evaluation outputs
```

The vMF-CLIP objective lives in `vMF_CLIP/src/vmf_clip/loss.py`
(norm → c → κ mapping, PPK score, contrastive loss); `model.py` exposes the
pre-normalized norms.

## Installation

Python 3.10 and a CUDA GPU.

```bash
python -m venv .env && source .env/bin/activate
pip install -r requirements.txt
```

The fork is loaded via `PYTHONPATH`, which the scripts set themselves.

## Data

| Dataset | Use | Location |
|---|---|---|
| CC3M (WebDataset) | training, calibration | `data/cc3m/` |
| COCO val2017 | evaluation | `data/coco/` |
| Flickr30k | evaluation | `data/nlphuji___flickr30k` |
| WIT-EN | evaluation | `data/wit/` (built by `scripts/build_wit_testset.py`) |

See `data/README.md` for the exact layout and the WIT-EN pool.

## Training

All runs use the paper's setting: CC3M, ViT-B/32, AdamW, lr 5e-4, batch 128,
30 epochs, one GPU per run.

```bash
cd scripts
./train_paper_models_3seeds.sh        # vMF-CLIP, c0 = 0.3, seeds 0/1/2
./train_openclip_baseline_3seeds.sh   # OpenCLIP baseline, seeds 0/1/2
cd ..
```

Checkpoints are written to `logs/<run name>/checkpoints/epoch_30.pt`. The runs
needed only for the appendix (other backbones, the c0 sweep, NormTemp,
batch 1024) are listed in [reproduce/README.md](reproduce/README.md#training).

## Reproducing the results

Run the shared preparation once (embedding cache, calibration anchors,
benchmark CSVs), then the script for the artifact you want:

```bash
python reproduce/prepare.py
```

| Main paper | Script |
|---|---|
| Table 1 (retrieval and concentration controls) | `python reproduce/table1.py` |
| Table 2 (per-dataset R@10 with 95% CI) | `python reproduce/table2_per_dataset.py` |
| Table 3 (top-1 verification AUROC) | `python reproduce/table3.py` |
| Table 4 (modality-wise decomposition) | `python reproduce/table4.py` |
| Figure 2 (Failure@10 examples by norm) | `python reproduce/figure2.py` |
| Figure 3 (κ → η̄ → H → R@10 chain) | `python reproduce/figure3.py` |
| Figure 4 (c0 sweep, ΔR@10) | `python reproduce/figure4.py` |

Every appendix result also has a script. The full list, the calibration
convention, environment variables and a paper ↔ code map are in
[reproduce/README.md](reproduce/README.md).

## Citation

TBA

## License

New code in `reproduce/`, `lib/`, `scripts/` and `baselines/` is released
under the MIT License (`LICENSE`). `vMF_CLIP/` and `Open_CLIP/` keep the
original open_clip license (`vMF_CLIP/LICENSE`). Upstream baseline code is not
redistributed (see `baselines/README.md`). `data/` and `results/` are not
covered by the MIT License; see `data/README.md`.
