#!/usr/bin/env python3
"""Appendix H (Figure Ap.4): incremental predictive value of pair eta.

One script for the whole artifact. Stage 1 runs the ridge-logistic probe
benchmark under the paper's train-calib calibration by wrapping
lib/eta_incremental_predictive.py unmodified (CC3M reference norms injected
via checkpoint metadata). Stage 2 renders the two-panel figure
eta_incremental_ppk.png/.pdf and prints the sign counts quoted in the text.

Stage 1 is skipped when incremental_{dataset_average,per_condition}.csv exist
(pass --force to recompute). Requires the embedding cache from
reproduce/prepare.py. Outputs: outputs/train_calib/eta_incremental_train_calib/
and outputs/figures/.

Usage (repo root): python reproduce/appendix_h.py [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "lib"
CALIB = ROOT / "results" / "calibration"
RESULTS = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "train_calib")) / "eta_incremental_train_calib"
OUT_DIR = Path(os.environ.get("VMF_CLIP_FIGURES_DIR", ROOT / "outputs" / "figures"))

os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
sys.path.insert(0, str(EVAL_DIR))

BASELINES = ("top1_score", "score_margin", "negative_softmax_entropy")
BASELINE_LABELS = {
    "top1_score": "Top-1 score",
    "score_margin": "Score margin",
    "negative_softmax_entropy": "Entropy",
}
DIRECTIONS = ("i2t", "t2i")
DIRECTION_LABELS = {"i2t": "I2T", "t2i": "T2I"}
DIRECTION_COLORS = {"i2t": "#326B9B", "t2i": "#D66B4D"}
DATASETS = ("coco", "flickr", "wit")
DATASET_LABELS = {"coco": "COCO", "flickr": "Flickr30k", "wit": "WIT-EN"}


# --------------------------------------------------------------------------
# Stage 1: probes under CC3M (train-calib) calibration.
# --------------------------------------------------------------------------
def compute() -> None:
    import eta_incremental_predictive as eip

    vmf_ckpt = os.environ.get(
        "VMF_CLIP_SEED_CKPT",
        str(ROOT / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}" / "checkpoints" / "epoch_30.pt"))
    openclip_ckpt = os.environ.get(
        "VMF_CLIP_OPENCLIP_SEED_CKPT",
        str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}" / "checkpoints" / "epoch_30.pt"))

    refs = {}
    for seed in (0, 1, 2):
        j = json.loads((CALIB / f"cc3m_norms_vmf_seed{seed}.json").read_text())
        refs[str(Path(vmf_ckpt.format(seed=seed)).resolve())] = (j["cc3m_mean_img_norm"], j["cc3m_mean_txt_norm"])
        j = json.loads((CALIB / f"cc3m_norms_openclip_seed{seed}.json").read_text())
        refs[str(Path(openclip_ckpt.format(seed=seed)).resolve())] = (j["cc3m_mean_img_norm"], j["cc3m_mean_txt_norm"])

    original = eip.checkpoint_metadata_and_scale

    def patched(path):
        metadata, scale = original(path)
        key = str(Path(path).resolve())
        if key in refs:
            img_ref, txt_ref = refs[key]
            metadata = dict(metadata) if isinstance(metadata, dict) else {}
            metadata["image_reference_norm"] = float(img_ref)
            metadata["text_reference_norm"] = float(txt_ref)
            print(f"[train-calib] injected CC3M refs for {key}", flush=True)
            return metadata, scale
        raise RuntimeError(f"no CC3M reference known for checkpoint {key}")

    eip.checkpoint_metadata_and_scale = patched

    sys.argv = ["appendix_h"]
    for seed in (0, 1, 2):
        sys.argv += ["--openclip-model-path", openclip_ckpt.format(seed=seed)]
    for seed in (0, 1, 2):
        sys.argv += ["--vmf-model-path", vmf_ckpt.format(seed=seed)]
    sys.argv += ["--data-root", os.environ["VMF_CLIP_DATA_ROOT"]]
    sys.argv += ["--output-dir", str(RESULTS)]
    if "VMF_CLIP_CACHE_DIR" in os.environ:
        sys.argv += ["--cache-dir", os.environ["VMF_CLIP_CACHE_DIR"]]
    eip.main()


# --------------------------------------------------------------------------
# Stage 2: figure + sign counts.
# --------------------------------------------------------------------------
def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_summary(rows, direction, baseline):
    matches = [
        row for row in rows
        if row["encoder"] == "vmf_clip" and row["retriever"] == "ppk"
        and row["direction"] == direction and row["baseline"] == baseline
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one summary row for {direction}/{baseline}; found {len(matches)}")
    return matches[0]


def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    summary = read_rows(RESULTS / "incremental_dataset_average.csv")
    per_condition = read_rows(RESULTS / "incremental_per_condition.csv")
    ppk = [r for r in per_condition if r["retriever"] == "ppk" and r["encoder"] == "vmf_clip"]

    # sign counts quoted in the section text
    sm = [r for r in ppk if r["baseline"] in ("top1_score", "score_margin")]
    en = [r for r in ppk if r["baseline"] == "negative_softmax_entropy"]
    print(f"score/margin: {sum(1 for r in sm if float(r['delta_AUROC']) > 0)}/{len(sm)} positive; "
          f"entropy: {sum(1 for r in en if float(r['delta_AUROC']) > 0)}/{len(en)} positive")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17,
        "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 14, "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(13.6, 4.8), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=(1.62, 1.0))

    # Panel A: before/after dumbbells
    ax = fig.add_subplot(grid[0, 0])
    entries = [(d, b) for d in DIRECTIONS for b in BASELINES]
    y_positions = []
    y = 0.0
    for index, _ in enumerate(entries):
        if index == len(BASELINES):
            y -= 0.7
        y_positions.append(y)
        y -= 1.0
    y_positions = np.array(y_positions)
    for y, (direction, baseline) in zip(y_positions, entries):
        row = select_summary(summary, direction, baseline)
        base = float(row["baseline_oof_AUROC_mean"])
        aug = float(row["baseline_plus_eta_oof_AUROC_mean"])
        color = DIRECTION_COLORS[direction]
        ax.plot([base, aug], [y, y], color=color, linewidth=2.4, alpha=0.78, zorder=2)
        ax.scatter(base, y, s=74, facecolor="white", edgecolor=color, linewidth=2.0, zorder=4)
        ax.scatter(aug, y, s=80, facecolor=color, edgecolor=color, linewidth=1.2, zorder=4)
        ax.text(aug + 0.004, y, f"+{aug - base:.3f}", va="center", ha="left", fontsize=13.5, color=color)
    ax.set_yticks(y_positions, [f"{DIRECTION_LABELS[d]}  ·  {BASELINE_LABELS[b]}" for d, b in entries])
    ax.set_xlim(0.57, 0.80)
    ax.set_xlabel("OOF AUROC for top-1 correctness")
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.8, zorder=0)
    ax.set_title(r"A. Prediction before and after adding $\eta$")
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#555555", markeredgewidth=1.6, markersize=9, label="Baseline"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#555555",
               markeredgecolor="#555555", markersize=9, label=r"Baseline + $\eta$"),
    ], frameon=False, loc="lower left", handletextpad=0.4)

    # Panel B: per-dataset increment beyond entropy
    ax = fig.add_subplot(grid[0, 1])
    values = np.empty((len(DATASETS), len(DIRECTIONS)))
    for di, dataset in enumerate(DATASETS):
        for ji, direction in enumerate(DIRECTIONS):
            sel = [float(r["delta_AUROC"]) for r in en
                   if r["dataset"] == dataset and r["direction"] == direction]
            assert len(sel) == 3, (dataset, direction, len(sel))
            values[di, ji] = np.mean(sel)
    limit = float(np.abs(values).max()) * 1.05
    image = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for ri in range(values.shape[0]):
        for ci in range(values.shape[1]):
            v = values[ri, ci]
            ax.text(ci, ri, f"{v:+.4f}", ha="center", va="center",
                    color="white" if abs(v) > 0.55 * limit else "#202020", fontsize=14)
    ax.set_xticks(np.arange(len(DIRECTIONS)), [DIRECTION_LABELS[d] for d in DIRECTIONS])
    ax.set_yticks(np.arange(len(DATASETS)), [DATASET_LABELS[d] for d in DATASETS])
    ax.set_title("B. $\\eta$ beyond entropy, by dataset")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.055, pad=0.04)
    colorbar.set_label(r"Mean $\Delta$AUROC over seeds", rotation=270, labelpad=18)
    colorbar.ax.tick_params(labelsize=12.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "eta_incremental_ppk.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "eta_incremental_ppk.pdf", bbox_inches="tight", facecolor="white")
    print("saved", OUT_DIR / "eta_incremental_ppk.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recompute stage 1 even if its CSVs exist")
    args = parser.parse_args()
    have_all = all((RESULTS / f).exists() for f in ("incremental_dataset_average.csv", "incremental_per_condition.csv"))
    if args.force or not have_all:
        compute()
    else:
        print(f"stage 1 CSVs found in {RESULTS}; skipping compute (use --force to redo)")
    render()


if __name__ == "__main__":
    main()
