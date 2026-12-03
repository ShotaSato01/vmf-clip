#!/usr/bin/env python3
"""Appendix B "Interventions on Retrieval Entropy" (text numbers + Table Ap. lambda).

Interventions on the trained vMF-CLIP models (no retraining), on the same galleries, from the
embedding cache (reproduce/prepare.py), CC3M calibration, factors
lambda in {0.25, 0.5, 0.75, 1, 1.5, 2, 4}:

  temperature : PPK logits scaled by lambda (changes entropy, never the ranking);
  kappa_q     : only the query concentrations scaled by lambda;
  exponent    : PPK exponent, i.e. the vMF densities raised to the power lambda. Since
                p^lambda is proportional to vMF(mu, lambda*kappa), the lambda-PPK has the closed form
                    lambda*l(kappa_i) + lambda*l(kappa_j) - l(lambda*rho_ij),
                rho_ij = ||kappa_i mu_i + kappa_j mu_j||, l = the implemented log C_d approximation
                (Eq. 4); lambda = 1 is the trained score.

Reports mean entropy H, R@1, R@10 and the fraction of queries whose top-1 changes relative to
lambda = 1 (three-dataset macro-average, mean over three seeds).

Outputs (outputs/train_calib/camera_ready/): entropy_interventions_per_seed.csv,
ppk_exponent_per_seed.csv. The compute stage is skipped when both exist (--force recomputes).

Usage (repo root): python reproduce/appendix_b_entropy_interventions.py [--force]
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
from vmf_clip.loss import log_c_vmf_approx  # noqa: E402

INTERV_CSV = cr.OUT / "entropy_interventions_per_seed.csv"
EXPONENT_CSV = cr.OUT / "ppk_exponent_per_seed.csv"
LAMBDAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)


@torch.no_grad()
def ppk_lambda(q_mu, c_mu, kq, kc, lam):
    """lambda-PPK (rows = queries); symmetric in (query, candidate)."""
    cos = q_mu @ c_mu.T
    rho = torch.sqrt((kq[:, None] ** 2 + kc[None, :] ** 2 + 2 * kq[:, None] * kc[None, :] * cos).clamp_min(1e-6))
    return (lam * log_c_vmf_approx(kq, cr.DIM)[:, None] + lam * log_c_vmf_approx(kc, cr.DIM)[None, :]
            - log_c_vmf_approx(lam * rho, cr.DIM))


def summary_row(d, base_top1):
    r = d["rank"]
    return {"mean_H": float(d["H"].mean()), "R@1": float((r <= 1).float().mean()),
            "R@10": float((r <= 10).float().mean()),
            "top1_changed_vs_lambda1": float((d["top1"] != base_top1).float().mean())}


@torch.no_grad()
def compute():
    interv, expo = [], []
    for label, pos in cr.iter_datasets():
        for seed in cr.SEEDS:
            tw = cr.towers("vmf_clip", seed, label)
            for direction, qt, ct in cr.DIRECTIONS:
                q_mu, _, kq = tw[qt]
                c_mu, _, kc = tw[ct]
                q_img = qt == "image"
                S1 = cr.score_matrix(q_mu, c_mu, kq, kc, "ppk", q_img)
                base_top1 = cr.details(S1, pos[direction], 1.0)["top1"]
                # the exponent sweep is compared with its own lambda = 1 evaluation (same formula)
                base_top1_exp = cr.details(ppk_lambda(q_mu, c_mu, kq, kc, 1.0), pos[direction], 1.0)["top1"]
                key = {"dataset": label, "direction": direction, "seed": seed}
                for lam in LAMBDAS:
                    d = cr.details(S1 * lam, pos[direction], 1.0)
                    interv.append({**key, "kind": "temperature", "lambda": lam, **summary_row(d, base_top1)})
                    d = cr.details(cr.score_matrix(q_mu, c_mu, kq * lam, kc, "ppk", q_img), pos[direction], 1.0)
                    interv.append({**key, "kind": "kappa_q", "lambda": lam, **summary_row(d, base_top1)})
                    d = cr.details(ppk_lambda(q_mu, c_mu, kq, kc, lam), pos[direction], 1.0)
                    expo.append({**key, "lambda": lam, **summary_row(d, base_top1_exp)})
                del S1
            del tw
            torch.cuda.empty_cache()
            print(f"[{label}] seed {seed} done", flush=True)
    cr.write_csv(INTERV_CSV, interv)
    cr.write_csv(EXPONENT_CSV, expo)


def aggregate(rows, **filters):
    """Mean over all (dataset, seed) rows = 3-dataset macro-average, mean over seeds."""
    out = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in filters.items()):
            out[float(r["lambda"])].append(r)
    return {lam: {m: float(np.mean([float(x[m]) for x in rs]))
                  for m in ("mean_H", "R@1", "R@10", "top1_changed_vs_lambda1")}
            for lam, rs in sorted(out.items())}


def report():
    interv, expo = cr.read_csv(INTERV_CSV), cr.read_csv(EXPONENT_CSV)
    print("\n=== Appendix B: interventions on vMF-CLIP PPK retrieval "
          "(3-dataset macro-avg, mean over 3 seeds) ===")
    for kind in ("temperature", "kappa_q"):
        for direction in ("i2t", "t2i"):
            agg = aggregate(interv, kind=kind, direction=direction)
            print(f"-- {kind} x lambda, {direction.upper()}")
            for lam, v in agg.items():
                print(f"  lambda={lam:<5} H={v['mean_H']:7.3f}  R@1={v['R@1']:.4f}  R@10={v['R@10']:.4f}  "
                      f"top-1 changed={v['top1_changed_vs_lambda1']:.3f}")
            r10 = [v["R@10"] for v in agg.values()]
            print(f"  H range {agg[LAMBDAS[0]]['mean_H']:.1f} -> {agg[LAMBDAS[-1]]['mean_H']:.1f}; "
                  f"R@10 - R@10(lambda=1) in [{min(r10) - agg[1.0]['R@10']:+.4f}, {max(r10) - agg[1.0]['R@10']:+.4f}]")

    print("\n=== Table Ap. lambda: PPK exponent sweep on the trained vMF-CLIP models ===")
    print(f"{'lambda':<20}" + "".join(f"{lam:>8g}" for lam in LAMBDAS))
    for direction in ("i2t", "t2i"):
        agg = aggregate(expo, direction=direction)
        D = direction.upper()
        print(f"{D + ' H':<20}" + "".join(f"{agg[lam]['mean_H']:>8.2f}" for lam in LAMBDAS))
        print(f"{D + ' R@10':<20}" + "".join(f"{agg[lam]['R@10']:>8.3f}" for lam in LAMBDAS))
        print(f"{D + ' top-1 changed':<20}" + "".join(f"{100 * agg[lam]['top1_changed_vs_lambda1']:>7.1f}%"
                                                         for lam in LAMBDAS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute even if the CSVs exist")
    args = parser.parse_args()
    if cr.need_compute([INTERV_CSV, EXPONENT_CSV], args.force):
        compute()
    report()


if __name__ == "__main__":
    main()
