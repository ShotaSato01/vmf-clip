#!/usr/bin/env python3
"""Appendix B numerical results: Table Ap.1 and the realized-similarity check.

One script for both quantitative artifacts of Appendix B:

  (1) Table Ap.1 — recovery of the operating point c0 after pushing the
      Banerjee kappa(c0) back through the implemented resultant-length
      approximation r_d (pure numerics, printed directly).
  (2) The realized-similarity statistics quoted in the "Comonotonicity"
      paragraph: the exact per-pair condition cos(theta) >= -kappa_c/kappa_q,
      which is satisfied by every realized pair under both calibrations, with
      a minimum margin of approximately 0.20. Summarized from
      cos_kappa_extremes.json if present, computed with --run-extremes via
      lib/measure_cos_kappa_extremes.py (needs checkpoints + datasets).

Usage (repo root): python reproduce/appendix_b.py [--dim 512] [--run-extremes]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTREMES_JSON_CANDIDATES = (
    Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "cos_kappa_extremes")) / "cos_kappa_extremes.json",
    ROOT / "results" / "main_c03" / "cos_kappa_extremes.json",
)


def kappa_banerjee(c: float, d: int) -> float:
    return c * (d - c * c) / (1.0 - c * c)


def r_d(kappa: float, d: int) -> float:
    alpha = (d - 1) / 2.0
    return kappa / (alpha + math.sqrt(alpha * alpha + kappa * kappa))


def recovery_table(dim: int) -> None:
    print(f"--- Table Ap.1 (d = {dim}) ---")
    print(f"{'c0':>4}  {'kappa(c0)':>10}  {'r_d(kappa(c0))':>14}  {'error':>9}")
    for c0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        kappa = kappa_banerjee(c0, dim)
        recovered = r_d(kappa, dim)
        print(f"{c0:>4}  {kappa:>10.1f}  {recovered:>14.5f}  {recovered - c0:>+9.5f}")


def summarize_extremes() -> None:
    path = next((p for p in EXTREMES_JSON_CANDIDATES if p.exists()), None)
    if path is None:
        print("\n--- realized-similarity check: no cos_kappa_extremes.json found ---")
        print("run: python reproduce/appendix_b.py --run-extremes  (needs checkpoints + datasets)")
        return
    print(f"\n--- realized-similarity check ({path}) ---")
    data = json.loads(path.read_text())
    variants = ("beta_cc3m", "beta_evalmean_table1")
    for seed, seed_block in data.get("seeds", {}).items():
        for dataset, block in seed_block.get("datasets", {}).items():
            print(f"  seed{seed} {dataset}: min_cosine={block['min_cosine']:.4f}")
            for variant in variants:
                b = block.get(variant)
                if b is None:
                    continue
                line = (f"    [{variant}] surrogate_thr="
                        f"{b['threshold_neg_half_kmin_over_kmax']:.4f}"
                        f" below_surrogate={100 * b['frac_at_or_below_threshold']:.3f}%")
                if "n_perpair_violations_i2t" in b:
                    line += (f" perpair_viol I2T={b['n_perpair_violations_i2t']}"
                             f" ({100 * b['frac_perpair_violations_i2t']:.4f}%)"
                             f" T2I={b['n_perpair_violations_t2i']}"
                             f" ({100 * b['frac_perpair_violations_t2i']:.4f}%)"
                             f" min_margin I2T={b['min_margin_i2t']:.4f}"
                             f" T2I={b['min_margin_t2i']:.4f}")
                print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=512, help="embedding dimension d")
    parser.add_argument("--run-extremes", action="store_true",
                        help="recompute the realized-similarity statistics from checkpoints")
    args = parser.parse_args()

    recovery_table(args.dim)
    if args.run_extremes:
        subprocess.run([sys.executable, str(ROOT / "lib" / "measure_cos_kappa_extremes.py")], check=True)
    summarize_extremes()


if __name__ == "__main__":
    main()
