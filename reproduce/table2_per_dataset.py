#!/usr/bin/env python3
"""Table 2 (camera-ready; per-dataset R@10) and Appendix E "Statistical Significance of
Retrieval Gains" (Table Ap. significance).

From the embedding cache (reproduce/prepare.py), for every dataset, direction and seed:
R@1/5/10 of OpenCLIP cosine, OpenCLIP PPK, vMF-CLIP cosine and vMF-CLIP PPK (CC3M
calibration). Gains are tested with a paired query bootstrap: each query's hit indicator is
averaged over the three seeds and queries are resampled 2,000 times (numpy default_rng(0));
the seed-sign count is the number of seeds whose recall difference is positive.

Prints
  * Table 2: per-dataset R@10 (three-seed means) of the four blocks and
    Delta = vMF-CLIP PPK - OpenCLIP cosine with its 95% CI;
  * Appendix E: Delta R@1/5/10 [95% CI] (seeds > 0) for vMF-CLIP PPK - OpenCLIP cosine and
    vMF-CLIP cosine - OpenCLIP cosine.

Outputs (outputs/train_calib/camera_ready/): recall_per_seed.csv, recall_bootstrap.csv.
The compute stage is skipped when both exist (--force recomputes).

Usage (repo root): python reproduce/table2_per_dataset.py [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402
import torch  # noqa: E402

RECALL_CSV = cr.OUT / "recall_per_seed.csv"
BOOT_CSV = cr.OUT / "recall_bootstrap.csv"
N_BOOT = 2000
BLOCKS = ("openclip/cosine", "openclip/ppk", "vmf_clip/cosine", "vmf_clip/ppk")
# All four comparisons are kept (in this order) so the bootstrap RNG stream, and hence every
# CI, is identical to the paper's; the paper reports the first two.
COMPARISONS = (("vmf_clip/ppk", "openclip/cosine"), ("vmf_clip/cosine", "openclip/cosine"),
               ("vmf_clip/ppk", "openclip/ppk"), ("vmf_clip/ppk", "vmf_clip/cosine"))
LABEL = {"coco": "COCO", "flickr": "Flickr30k", "wit": "WIT-EN"}


@torch.no_grad()
def compute():
    recall, hits = [], {}
    for label, pos in cr.iter_datasets():
        for seed in cr.SEEDS:
            for encoder in ("openclip", "vmf_clip"):
                tw = cr.towers(encoder, seed, label)
                for direction, qt, ct in cr.DIRECTIONS:
                    q_mu, _, kq = tw[qt]
                    c_mu, _, kc = tw[ct]
                    for rule in ("cosine", "ppk"):
                        S = cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image")
                        r = cr.details(S, pos[direction], 1.0)["rank"]
                        block = f"{encoder}/{rule}"
                        hits[(label, direction, block, seed)] = torch.stack([r <= 1, r <= 5, r <= 10], 1)
                        recall.append({"dataset": label, "direction": direction, "block": block, "seed": seed,
                                       "R@1": float((r <= 1).float().mean()), "R@5": float((r <= 5).float().mean()),
                                       "R@10": float((r <= 10).float().mean())})
                del tw
                torch.cuda.empty_cache()
            print(f"[{label}] seed {seed} done", flush=True)

    rng = np.random.default_rng(0)
    boot = []
    for label in cr.DATASETS:
        for direction in ("i2t", "t2i"):
            for a, b in COMPARISONS:
                ha = torch.stack([hits[(label, direction, a, s)] for s in cr.SEEDS]).float()  # [S,Q,3]
                hb = torch.stack([hits[(label, direction, b, s)] for s in cr.SEEDS]).float()
                diff = (ha - hb).mean(0).numpy()      # [Q,3] seed-averaged per-query difference
                per_seed = (ha - hb).mean(1).numpy()  # [S,3]
                Q = diff.shape[0]
                bs = diff[rng.integers(0, Q, size=(N_BOOT, Q))].mean(1)  # [B,3]
                for j, k in enumerate((1, 5, 10)):
                    boot.append({"dataset": label, "direction": direction, "a": a, "b": b, "k": k,
                                 "delta": float(diff[:, j].mean()),
                                 "ci_lo": float(np.quantile(bs[:, j], 0.025)),
                                 "ci_hi": float(np.quantile(bs[:, j], 0.975)),
                                 "seeds_positive": int((per_seed[:, j] > 0).sum()),
                                 "per_seed": " ".join(f"{v:+.4f}" for v in per_seed[:, j])})
    cr.write_csv(RECALL_CSV, recall)
    cr.write_csv(BOOT_CSV, boot)


def d3(x: float) -> str:
    """Paper style: +.026 / -.002 (sign kept for -0.000)."""
    s = f"{x:+.3f}"
    return s[0] + s[2:] if s[1] == "0" else s


def report():
    recall, boot = cr.read_csv(RECALL_CSV), cr.read_csv(BOOT_CSV)

    def r10(label, direction, block):
        v = [float(r["R@10"]) for r in recall
             if r["dataset"] == label and r["direction"] == direction and r["block"] == block]
        assert len(v) == len(cr.SEEDS)
        return float(np.mean(v))

    def b(label, direction, a, bb, k):
        (row,) = [r for r in boot if r["dataset"] == label and r["direction"] == direction
                  and r["a"] == a and r["b"] == bb and r["k"] == str(k)]
        return row

    print("\n=== Table 2: per-dataset R@10 (ViT-B/32, three-seed means) ===")
    print(f"{'Dataset':<10}{'Dir':<5}{'OC cos':>8}{'OC PPK':>8}{'vMF cos':>9}{'vMF PPK':>9}   Delta [95% CI]")
    for label in cr.DATASETS:
        for direction in ("i2t", "t2i"):
            vals = [r10(label, direction, blk) for blk in BLOCKS]
            row = b(label, direction, "vmf_clip/ppk", "openclip/cosine", 10)
            print(f"{LABEL[label]:<10}{direction.upper():<5}" + "".join(f"{v:>8.3f}" for v in vals[:2])
                  + "".join(f"{v:>9.3f}" for v in vals[2:])
                  + f"   {d3(float(row['delta']))} [{d3(float(row['ci_lo']))}, {d3(float(row['ci_hi']))}]")

    print("\n=== Appendix E: paired query-bootstrap recall differences: Delta [95% CI] (seeds > 0) ===")
    for a, bb, title in (("vmf_clip/ppk", "openclip/cosine", "vMF-CLIP PPK - OpenCLIP cosine"),
                         ("vmf_clip/cosine", "openclip/cosine", "vMF-CLIP cosine - OpenCLIP cosine")):
        print(f"-- {title}")
        print(f"{'Dataset':<10}{'Dir':<5}" + "".join(f"{'Delta R@' + str(k):<30}" for k in (1, 5, 10)))
        for label in cr.DATASETS:
            for direction in ("i2t", "t2i"):
                cells = []
                for k in (1, 5, 10):
                    r = b(label, direction, a, bb, k)
                    cells.append(f"{d3(float(r['delta']))} [{d3(float(r['ci_lo']))}, {d3(float(r['ci_hi']))}] "
                                 f"({r['seeds_positive']}/3)")
                print(f"{LABEL[label]:<10}{direction.upper():<5}" + "".join(f"{c:<30}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute even if the CSVs exist")
    args = parser.parse_args()
    if cr.need_compute([RECALL_CSV, BOOT_CSV], args.force):
        compute()
    report()


if __name__ == "__main__":
    main()
