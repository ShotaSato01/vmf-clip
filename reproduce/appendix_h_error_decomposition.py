#!/usr/bin/env python3
"""Appendix H "Error Decomposition" (Table Ap. error decomposition).

For each encoder (OpenCLIP, vMF-CLIP), direction, k in {1, 10}, dataset and seed, counts the
queries whose hit@k changes when the SAME encoder switches from cosine to PPK retrieval
(CC3M calibration, embedding cache from reproduce/prepare.py): fixed by PPK (cosine miss ->
PPK hit), broken by PPK (cosine hit -> PPK miss), both, neither. The table sums the counts over
the three datasets and averages over the three seeds; also prints the fixed/broken ratio
(e.g., vMF-CLIP top-1 I2T: 2.8x).

Output (outputs/train_calib/camera_ready/): error_decomposition_per_seed.csv. The compute stage
is skipped when it exists (--force recomputes).

Usage (repo root): python reproduce/appendix_h_error_decomposition.py [--force]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402
import torch  # noqa: E402

DECOMP_CSV = cr.OUT / "error_decomposition_per_seed.csv"
COUNTS = ("both", "ppk_fixes", "ppk_breaks", "neither", "n")


@torch.no_grad()
def compute():
    rows = []
    for label, pos in cr.iter_datasets():
        for seed in cr.SEEDS:
            for encoder in ("openclip", "vmf_clip"):
                tw = cr.towers(encoder, seed, label)
                for direction, qt, ct in cr.DIRECTIONS:
                    q_mu, _, kq = tw[qt]
                    c_mu, _, kc = tw[ct]
                    rank = {rule: cr.details(cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image"),
                                             pos[direction], 1.0)["rank"] for rule in ("cosine", "ppk")}
                    for k in (1, 10):
                        hc, hp = rank["cosine"] <= k, rank["ppk"] <= k
                        rows.append({"dataset": label, "direction": direction, "encoder": encoder, "seed": seed,
                                     "k": k, "both": int((hc & hp).sum()), "ppk_fixes": int((~hc & hp).sum()),
                                     "ppk_breaks": int((hc & ~hp).sum()), "neither": int((~hc & ~hp).sum()),
                                     "n": int(hc.numel())})
                del tw
                torch.cuda.empty_cache()
            print(f"[{label}] seed {seed} done", flush=True)
    cr.write_csv(DECOMP_CSV, rows)


def report():
    rows = cr.read_csv(DECOMP_CSV)
    per_seed = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for key in COUNTS:
            per_seed[(r["encoder"], r["direction"], r["k"], r["seed"])][key] += int(r[key])
    print("\n=== Table Ap. error decomposition: cosine -> PPK on the same encoder "
          "(summed over 3 datasets, mean over 3 seeds) ===")
    print(f"{'Encoder':<10}{'Dir':<5}{'@k':<4}{'fixed':>9}{'broken':>9}{'net':>9}{'fixed/broken':>14}")
    for enc in ("openclip", "vmf_clip"):
        for direction in ("i2t", "t2i"):
            for k in ("1", "10"):
                tot = {key: float(np.mean([per_seed[(enc, direction, k, str(s))][key] for s in cr.SEEDS]))
                       for key in COUNTS}
                fx, br = tot["ppk_fixes"], tot["ppk_breaks"]
                print(f"{enc:<10}{direction.upper():<5}{k:<4}{fx:>9.1f}{br:>9.1f}{fx - br:>+9.1f}{fx / br:>14.2f}"
                      f"   (both {tot['both']:.0f}, n {tot['n']:.0f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute even if the CSV exists")
    args = parser.parse_args()
    if cr.need_compute([DECOMP_CSV], args.force):
        compute()
    report()


if __name__ == "__main__":
    main()
