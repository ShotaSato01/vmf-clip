# Probabilistic baselines (Appendix H, "Probabilistic Baselines")

Code to reproduce Table `tab:app_prob_baselines`: ProLIP, PCME++ and ProbVLM trained / fitted under our
protocol (CC3M, ViT-B/32, seeds 0/1/2) and scored with the same evaluation pools, top-1 verification AUROC
and R@10 macro average as Tables 1 and 3 of the paper.

| Method | Upstream (commit) | License | What we change | Folder |
|---|---|---|---|---|
| ProLIP | [naver-ai/prolip](https://github.com/naver-ai/prolip) (`59f6324`) | MIT | one added model config (`.patch`); official training script flags with our data / epochs / batch | [`prolip/`](prolip/README.md) |
| PCME++ | [naver-ai/pcmepp](https://github.com/naver-ai/pcmepp) (`8829c0d`) | MIT | official loss / GPO / Mixup files used unmodified; heads re-created on our OpenCLIP towers; official fine-tuning recipe from each seed's OpenCLIP | [`pcmepp/`](pcmepp/README.md) |
| ProbVLM | [ExplainableML/ProbVLM](https://github.com/ExplainableML/ProbVLM) (`cb69f28`) | MIT | softplus α/β heads with lower bounds (official ReLU heads degenerate); NLL 1, cross-modal 1e-4, 60k steps, 512k CC3M pairs | [`probvlm/`](probvlm/README.md) |

No upstream code is distributed here: ProLIP is used from an upstream checkout plus our patch, and the few
PCME++ / ProbVLM files that are needed are fetched from upstream by `pcmepp/fetch_official.sh` and
`probvlm/official_check/extract_official.py` (both git-ignored).

`eval_common.py` holds the shared evaluation helpers (pools and ground truth from `lib/retrieval_base.py`,
`lib/table1_ablation.RetrievalImageDataset`, `lib/table2_confidence_core.binary_auroc`).

```bash
# after training / evaluating the three baselines (see each README):
python reproduce/appendix_h_prob_baselines.py
```

Environment variables: `VMF_CLIP_PROB_BASELINES_DIR` (results; default `outputs/prob_baselines`),
`VMF_CLIP_DATA_ROOT`, `VMF_CLIP_OPENCLIP_SEED_CKPT`, `VMF_CLIP_CACHE_DIR`, `VMF_CLIP_PROLIP_SEED_CKPT`,
`VMF_CLIP_DEVICE` (default `cuda` if available).
