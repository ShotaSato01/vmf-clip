#!/usr/bin/env python3
"""Figure 4 (camera-ready): sensitivity to the operating points (c_i, c_t).

R@10 difference in points of vMF-CLIP PPK from OpenCLIP cosine, averaged over COCO, Flickr30k
and WIT-EN, for the 5x5 (c_i, c_t) sweep, one panel per direction (one-column width). Same data
as Appendix D: the aggregated grid CSV (outputs/aggregate_vmf_clip/table1_ablation_full_grid.csv
from `reproduce/appendix_d.py --run-grid`, else the shipped results/c0_grid/ copy).

Output: c0_delta_main.pdf/.png in VMF_CLIP_FIGURES_DIR (default outputs/figures/); prints the
(0.3, 0.3) cell and the colour-scale limit.

Usage (repo root): python reproduce/figure4.py
"""
from __future__ import annotations

import numpy as np

from appendix_d import GRID, OUT_DIR, load_grid, mean_r10


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = load_grid()
    delta = {d: 100 * np.array([[mean_r10(rows, ci, ct, "vMF-CLIP", "PPK", d)
                                 - mean_r10(rows, ci, ct, "OpenCLIP", "Cosine", d)
                                 for ct in GRID] for ci in GRID]) for d in ("I2T", "T2I")}
    lim = max(np.abs(v).max() for v in delta.values())

    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.95), constrained_layout=True)
    for k, d in enumerate(("I2T", "T2I")):
        a = ax[k]
        im = a.imshow(delta[d], cmap="RdBu", vmin=-lim, vmax=lim)
        a.set_title(d, fontsize=8, pad=3)
        a.set_xticks(range(5), [str(v) for v in GRID])
        a.set_yticks(range(5), [str(v) for v in GRID])
        a.tick_params(length=0, pad=1.5)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_xlabel("text $c_t$", labelpad=1)
        if k == 0:
            a.set_ylabel("image $c_i$", labelpad=1)
        else:
            a.set_yticklabels([])
        for i in range(5):
            for j in range(5):
                v = delta[d][i, j]
                a.text(j, i, "0.0" if abs(v) < 0.05 else f"{v:+.1f}", ha="center", va="center", fontsize=6.3,
                       color="w" if abs(v) > 0.55 * lim else "k",
                       fontweight="bold" if (GRID[i], GRID[j]) == (0.3, 0.3) else "normal")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, shrink=0.85)
    cb.ax.tick_params(labelsize=6.5, length=2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "c0_delta_main.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT_DIR / "c0_delta_main.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
    print(f"Delta R@10 at (0.3, 0.3): I2T {delta['I2T'][1, 1]:+.2f}  T2I {delta['T2I'][1, 1]:+.2f} points; "
          f"colour limit +/-{lim:.2f}")
    for d in ("I2T", "T2I"):
        print(f"{d} (rows c_i, cols c_t = {GRID}):")
        for ci, row in zip(GRID, delta[d]):
            print(f"  c_i={ci}: " + " ".join(f"{v:+5.1f}" for v in row))
    print(f"wrote {OUT_DIR / 'c0_delta_main.pdf'} and .png")


if __name__ == "__main__":
    main()
