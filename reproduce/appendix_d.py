#!/usr/bin/env python3
"""Appendix D: the (c_i, c_t) sweep — Figure Ap.2, the regime analysis, and
Table Ap.3's numbers.

One script for the whole artifact, in two parts:

  Grid evaluation (optional, GPU; --run-grid): evaluates each of the 25
  trained sweep checkpoints with lib/selective_retrieval_grid.py and
  aggregates them with lib/aggregate_table1_grid.py. Training the grid is
  scripts/train_ci_ct_grid.sh.

  Rendering + regime analysis (default): from the aggregated grid CSV
  renders the 2x2 heatmap c0_heatmap.png/.pdf and prints every number of the
  regime discussion: kappa at the operating points, the corner Phi values, the
  symmetric-diagonal Phi/gamma and R@10 trace, the best cell, and the 25-cell
  Pearson correlation (~ -0.86).

Usage (repo root): python reproduce/appendix_d.py [--run-grid]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get("VMF_CLIP_FIGURES_DIR", ROOT / "outputs" / "figures"))
FRESH_CSV = ROOT / "outputs" / "aggregate_vmf_clip" / "table1_ablation_full_grid.csv"
SHIPPED_CSV = ROOT / "results" / "c0_grid" / "table1_ablation_full_grid.csv"

D = 512
ALPHA = (D - 1) / 2.0
GAMMA = 45.1
GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
DATASETS = ["coco", "flickr30k", "wit"]
TAGS = ["01", "03", "05", "07", "09"]


def cell_cc3m_refs(vmf_ckpt: Path) -> tuple[float, float]:
    """Held-out CC3M mean norms for one sweep checkpoint (the paper's calibration).

    Each sweep cell is its own training run, so each needs its own reference
    means; computed with the same 12k held-out pairs as appendix_g.
    """
    sys.path.insert(0, str(ROOT / "reproduce"))
    sys.path.insert(0, str(ROOT / "lib"))
    import torch
    import table1_ablation as ab
    from appendix_g import cc3m_mean_norms
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, pp, _, _, _ = ab.load_model(
        source_path=str(ROOT / "vMF_CLIP" / "src"),
        model_path=ab.resolve_checkpoint_path(str(vmf_ckpt)),
        model_name_cli=None, device=device)
    model.eval()
    img, txt = cc3m_mean_norms(model, pp, tok)
    del model
    torch.cuda.empty_cache() if device.type == "cuda" else None
    return img, txt


def run_grid() -> None:
    openclip = os.environ.get(
        "VMF_CLIP_OPENCLIP_SEED_CKPT",
        str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}" / "checkpoints" / "epoch_30.pt")).format(seed=0)
    for ci in TAGS:
        for ct in TAGS:
            vmf = ROOT / "logs" / f"vmf_clip_vit_b32_cc3m_ci{ci}_ct{ct}_seed0" / "checkpoints" / "epoch_30.pt"
            img_ref, txt_ref = cell_cc3m_refs(vmf)
            subprocess.run([
                sys.executable, str(ROOT / "lib" / "selective_retrieval_grid.py"),
                "--openclip-model-path", openclip,
                "--vmf-clip-model-path", str(vmf),
                "--vmf-clip-image-target-confidence", f"0.{ci.lstrip('0') or '1'}",
                "--vmf-clip-text-target-confidence", f"0.{ct.lstrip('0') or '1'}",
                "--vmf-clip-image-reference-norm", str(img_ref),
                "--vmf-clip-text-reference-norm", str(txt_ref),
                "--output-dir-label", f"ci{ci}_ct{ct}",
            ], check=True)
    subprocess.run([sys.executable, str(ROOT / "lib" / "aggregate_table1_grid.py")], check=True)


def load_grid() -> list[dict[str, str]]:
    path = FRESH_CSV if FRESH_CSV.exists() else SHIPPED_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"no grid CSV found ({FRESH_CSV}); train the sweep with scripts/train_ci_ct_grid.sh "
            "and run this script with --run-grid")
    print(f"grid CSV: {path}")
    return list(csv.DictReader(open(path)))


def mean_r10(rows, ci, ct, encoder, score, direction) -> float:
    key = f"{direction}_R@10"
    vals = [float(r[key]) for r in rows
            if r["ci"] == str(ci) and r["ct"] == str(ct)
            and r["Encoder"] == encoder and r["Score"] == score
            and r["Dataset"] in DATASETS]
    assert len(vals) == len(DATASETS), (ci, ct, encoder, score, len(vals))
    return float(np.mean(vals))


def render_heatmap(rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12.5,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    })
    vmf = {d: np.array([[mean_r10(rows, ci, ct, "vMF-CLIP", "PPK", d) for ct in GRID] for ci in GRID])
           for d in ["I2T", "T2I"]}
    base = {d: np.array([[mean_r10(rows, ci, ct, "OpenCLIP", "Cosine", d) for ct in GRID] for ci in GRID])
            for d in ["I2T", "T2I"]}

    fig, ax = plt.subplots(2, 2, figsize=(10.4, 8.6), constrained_layout=True)
    for col, d in enumerate(["I2T", "T2I"]):
        a = ax[0][col]
        im = a.imshow(vmf[d], cmap="viridis")
        a.set_title(f"vMF-CLIP PPK R@10 ({d})", pad=8)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)

        b = ax[1][col]
        delta = vmf[d] - base[d]
        lim = np.abs(delta).max()
        im2 = b.imshow(delta, cmap="RdBu", vmin=-lim, vmax=lim)
        b.set_title(f"$\\Delta$R@10 vs. OpenCLIP cosine ({d})", pad=8)
        fig.colorbar(im2, ax=b, fraction=0.046, pad=0.03)

        for a_ in (a, b):
            a_.set_xticks(range(5), [str(v) for v in GRID])
            a_.set_yticks(range(5), [str(v) for v in GRID])
            a_.tick_params(length=0)
            for spine in a_.spines.values():
                spine.set_visible(False)
        b.set_xlabel("text target confidence ($c_t$)")
        if col == 0:
            a.set_ylabel("image target confidence ($c_i$)")
            b.set_ylabel("image target confidence ($c_i$)")

        for i in range(5):
            for j in range(5):
                a.text(j, i, f"{vmf[d][i, j]:.3f}", ha="center", va="center",
                       color="w" if vmf[d][i, j] < vmf[d].max() * 0.75 else "k", fontsize=10.5)
                dv = delta[i, j]
                b.text(j, i, f"{dv:+.3f}", ha="center", va="center",
                       color="w" if abs(dv) > 0.6 * lim else "#202020", fontsize=10.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "c0_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "c0_heatmap.pdf", bbox_inches="tight", facecolor="white")
    print("saved", OUT_DIR / "c0_heatmap.png")


def kappa(c: float) -> float:
    return c * (D - c * c) / (1.0 - c * c)


def phi(ci: float, ct: float) -> float:
    ki, kt = kappa(ci), kappa(ct)
    rho = ki + kt  # cos(theta) = 1
    return ki * kt / (ALPHA + math.sqrt(ALPHA * ALPHA + rho * rho))


def regime_analysis(rows) -> None:
    def avg(ci, ct):
        vals = [(float(r["I2T_R@10"]) + float(r["T2I_R@10"])) / 2.0 for r in rows
                if r["ci"] == str(ci) and r["ct"] == str(ct)
                and r["Encoder"] == "vMF-CLIP" and r["Score"] == "PPK" and r["Dataset"] in DATASETS]
        assert len(vals) == len(DATASETS), (ci, ct, len(vals))
        return float(np.mean(vals))

    print(f"\n--- regime analysis (d={D}, gamma={GAMMA}) ---")
    print("kappa at the operating points:")
    for c in GRID:
        print(f"  c0={c}: kappa={kappa(c):8.1f}")
    print("regime corners (Phi at cos(theta)=1, 3-dataset avg R@10):")
    for ci, ct, name in ((0.1, 0.1, "both low"), (0.9, 0.9, "both high"),
                         (0.1, 0.9, "imbalanced"), (0.9, 0.1, "imbalanced (sym)"),
                         (0.3, 0.3, "paper operating point")):
        print(f"  ({ci},{ct}) {name:22s} Phi={phi(ci, ct):8.1f}  "
              f"Phi/gamma={phi(ci, ct) / GAMMA:6.2f}x  R@10={avg(ci, ct):.3f}")
    print("symmetric diagonal:")
    for c in GRID:
        print(f"  c0={c}: Phi={phi(c, c):8.1f}  Phi/gamma={phi(c, c) / GAMMA:6.2f}x  R@10={avg(c, c):.3f}")

    logdist, r10 = [], []
    best = (None, -1.0)
    for ci in GRID:
        for ct in GRID:
            value = avg(ci, ct)
            logdist.append(abs(math.log(phi(ci, ct) / GAMMA)))
            r10.append(value)
            if value > best[1]:
                best = ((ci, ct), value)
    r = float(np.corrcoef(logdist, r10)[0, 1])
    print(f"best cell: {best[0]} R@10={best[1]:.3f}")
    print(f"Pearson r( |log(Phi/gamma)|, R@10 ) over all 25 cells = {r:+.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-grid", action="store_true",
                        help="evaluate the 25 sweep checkpoints and re-aggregate before rendering")
    args = parser.parse_args()
    if args.run_grid:
        run_grid()
    rows = load_grid()
    render_heatmap(rows)
    regime_analysis(rows)


if __name__ == "__main__":
    main()
