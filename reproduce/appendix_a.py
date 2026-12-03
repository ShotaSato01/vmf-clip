#!/usr/bin/env python3
"""Appendix A: quantifying the motivating observation (OpenCLIP, COCO I2T).

For every COCO image-to-text query of one OpenCLIP baseline checkpoint,
records the pre-normalized image-feature norm and the rank of the best
ground-truth caption under cosine retrieval, then renders the two panels of
the Appendix A figure:

  failure_severity_by_norm.png     among Failure@10 queries (all GT captions
                                   outside the top 10), median best-GT rank
                                   per image-norm decile
  all_queries_rank_recall_by_norm.png
                                   median best-GT rank and Recall@10 per
                                   image-norm decile, over all queries

Error bars are bootstrap 95% confidence intervals of the median
(2,000 resamples, seed 2027). Headline statistics (lowest vs highest decile,
bottom vs top 20%) are printed.

Usage (repo root):
    python reproduce/appendix_a.py \
      [--model-path logs/Open_CLIP_shared_baseline/checkpoints/epoch_30.pt]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "lib"
SRC = ROOT / "vMF_CLIP" / "src"
OUT = Path(os.environ.get("VMF_CLIP_FIGURES_DIR", ROOT / "outputs" / "figures"))
os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
sys.path.insert(0, str(EVAL_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import retrieval_base as base  # noqa: E402
import table1_ablation as ab  # noqa: E402
from norm_analysis import default_split_for_data  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_BOOT = 2000
BOOT_SEED = 2027

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13.5,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 12,
})


def bootstrap_median_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    med = float(np.median(values))
    if values.size < 2:
        return med, med, med
    meds = np.median(rng.choice(values, size=(N_BOOT, values.size), replace=True), axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return med, float(lo), float(hi)


@torch.no_grad()
def best_gt_ranks(img_mu: torch.Tensor, txt_mu: torch.Tensor, image_to_text, chunk=256) -> np.ndarray:
    """Rank (0-based) of the best-ranked ground-truth caption per image query."""
    ranks = np.empty(img_mu.shape[0], dtype=np.int64)
    txt = txt_mu.to(DEVICE)
    for start in range(0, img_mu.shape[0], chunk):
        scores = img_mu[start:start + chunk].to(DEVICE) @ txt.T
        order = scores.argsort(dim=1, descending=True)
        position = order.argsort(dim=1)
        for row, gt in enumerate(image_to_text[start:start + chunk]):
            gt_idx = torch.tensor(sorted(gt), device=DEVICE)
            ranks[start + row] = int(position[row, gt_idx].min())
    return ranks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default=str(ROOT / "logs" / "Open_CLIP_shared_baseline" / "checkpoints" / "epoch_30.pt"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    (data_arg, _label), = base.resolve_dataset_jobs("coco")
    records = base.load_records(data_arg, default_split_for_data(data_arg))
    captions, image_to_text, _ = base.build_ground_truth(records)
    print(f"COCO: {len(records)} images / {len(captions)} captions", flush=True)

    model, tok, pp, _, _, name = ab.load_model(
        source_path=SRC, model_path=ab.resolve_checkpoint_path(args.model_path),
        model_name_cli=None, device=DEVICE)
    model.eval()
    print(f"model = {name}", flush=True)
    _, img_mu, img_n = ab.encode_raw_image_features(model, records, pp, args.batch_size, 4, DEVICE)
    _, txt_mu, _ = ab.encode_raw_text_features(model, tok, captions, args.batch_size, DEVICE)
    del model
    torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

    image_to_text = [sorted(int(x) for x in s) for s in image_to_text]
    ranks = best_gt_ranks(img_mu, txt_mu, image_to_text)
    norms = img_n.float().numpy()

    deciles = np.quantile(norms, np.linspace(0, 1, 11))
    bin_idx = np.clip(np.digitize(norms, deciles[1:-1]), 0, 9)
    failed = ranks >= 10  # Failure@10: no GT caption in the top 10
    rng = np.random.default_rng(BOOT_SEED)

    # ---- headline statistics ----
    med_fail = [np.median(ranks[failed & (bin_idx == b)]) + 1 for b in range(10)]
    bottom20 = np.median(ranks[failed & (bin_idx <= 1)]) + 1
    top20 = np.median(ranks[failed & (bin_idx >= 8)]) + 1
    med_all_low = np.median(ranks[bin_idx == 0]) + 1
    r10 = [(ranks[bin_idx == b] < 10).mean() for b in range(10)]
    print(f"failure median rank: lowest decile {med_fail[0]:.1f} vs highest {med_fail[-1]:.1f}")
    print(f"failure median rank: bottom 20% {bottom20:.1f} vs top 20% {top20:.1f}")
    print(f"all-queries median rank lowest decile {med_all_low:.1f}; "
          f"R@10 {r10[0]*100:.1f}% -> {r10[-1]*100:.1f}%")

    # ---- panel 1: failure severity ----
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    xs = np.arange(1, 11)
    med, lo, hi = zip(*(bootstrap_median_ci(ranks[failed & (bin_idx == b)] + 1, rng) for b in range(10)))
    ax.errorbar(xs, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
                fmt="o-", color="#326B9B", lw=2, capsize=3)
    ax.set_xlabel("image-feature norm decile (low → high)")
    ax.set_ylabel("median rank of best GT caption")
    ax.set_title("Failure@10 queries: how deep the answer sinks")
    ax.set_xticks(xs)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "failure_severity_by_norm.png", dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT / "failure_severity_by_norm.png")

    # ---- panel 2: all-queries rank + R@10 overlay ----
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    med, lo, hi = zip(*(bootstrap_median_ci(ranks[bin_idx == b] + 1, rng) for b in range(10)))
    ax.errorbar(xs, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
                fmt="o-", color="#326B9B", lw=2, capsize=3, label="median rank (left)")
    ax.set_xlabel("image-feature norm decile (low → high)")
    ax.set_ylabel("median rank of best GT caption")
    ax.set_xticks(xs)
    ax2 = ax.twinx()
    boot_r10 = []
    for b in range(10):
        vals = (ranks[bin_idx == b] < 10).astype(float)
        samples = rng.choice(vals, size=(N_BOOT, vals.size), replace=True).mean(axis=1)
        boot_r10.append((vals.mean(), *np.percentile(samples, [2.5, 97.5])))
    m, lo2, hi2 = zip(*boot_r10)
    ax2.errorbar(xs + 0.12, m, yerr=[np.array(m) - np.array(lo2), np.array(hi2) - np.array(m)],
                 fmt="s--", color="#D66B4D", lw=2, capsize=3, label="Recall@10 (right)")
    ax2.set_ylabel("Recall@10")
    ax.set_title("All queries: rank and Recall@10 by norm")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "all_queries_rank_recall_by_norm.png", dpi=200, bbox_inches="tight", facecolor="white")
    print("saved", OUT / "all_queries_rank_recall_by_norm.png")


if __name__ == "__main__":
    main()
