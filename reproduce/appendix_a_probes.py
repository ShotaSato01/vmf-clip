#!/usr/bin/env python3
"""Appendix A "Norm Equivalence and Probes" (Table Ap. probes and the numbers in its text).

From the embedding cache (reproduce/prepare.py), for the top-1 pair selected by each retrieval
block (OpenCLIP cosine / PPK, vMF-CLIP cosine / PPK), dataset, direction and seed:

  * single signals (no fitting) of top-1 correctness: raw query/candidate norm, kappa_q,
    kappa_c (identical AUROC to the raw norms: the norm->kappa map is monotone), top-1
    cosine, pair eta, negative entropy, margin;
  * 5-fold out-of-fold logistic probes on (cos), (log n_q, log n_c), (log n_q, log n_c, cos),
    (eta), (log n_q, log n_c, cos, eta);
  * same-pairs comparison: the (log n_q, log n_c) probe fitted with the norms of EACH encoder on
    the identical top-1 pairs selected by OpenCLIP cosine, vMF-CLIP cosine and vMF-CLIP PPK
    (pair correctness does not depend on the encoder).

All AUROCs are three-dataset macro-averages, mean +/- sd over the three seeds.

Outputs (outputs/train_calib/camera_ready/): probes_per_seed.csv, same_pairs_probe_per_seed.csv.
The compute stage is skipped when both exist (--force recomputes).

Usage (repo root): python reproduce/appendix_a_probes.py [--force]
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

PROBES_CSV = cr.OUT / "probes_per_seed.csv"
SAME_CSV = cr.OUT / "same_pairs_probe_per_seed.csv"
BLOCKS = ("openclip/cosine", "vmf_clip/cosine", "vmf_clip/ppk", "openclip/ppk")
SELECTORS = (("openclip", "cosine"), ("vmf_clip", "cosine"), ("vmf_clip", "ppk"))


def log_norms(nq, nc):
    return [nq.clamp_min(1e-6).log(), nc.clamp_min(1e-6).log()]


@torch.no_grad()
def compute():
    probes, same = [], []
    for label, pos in cr.iter_datasets():
        for seed in cr.SEEDS:
            tw = {e: cr.towers(e, seed, label) for e in ("openclip", "vmf_clip")}
            for encoder in ("openclip", "vmf_clip"):
                for direction, qt, ct in cr.DIRECTIONS:
                    q_mu, q_n, kq = tw[encoder][qt]
                    c_mu, c_n, kc = tw[encoder][ct]
                    for rule in ("cosine", "ppk"):
                        S = cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image")
                        scale = cr.LOGIT_SCALE[(encoder, seed)] if rule == "cosine" else 1.0
                        d = cr.details(S, pos[direction], scale)
                        del S
                        top1 = d["top1"].to(cr.DEVICE)
                        correct = d["rank"] == 1
                        cos1 = (q_mu * c_mu[top1]).sum(1)
                        kc1, nc = kc[top1], c_n[top1]
                        e = cr.eta(kq, kc1, cos1)
                        sig = {"raw_norm_q": q_n, "raw_norm_c": nc, "kappa_q": kq, "kappa_c": kc1,
                               "top1_cos": cos1, "pair_eta": e, "neg_entropy": -d["H"], "margin": d["margin"]}
                        row0 = {"dataset": label, "direction": direction, "block": f"{encoder}/{rule}",
                                "seed": seed, "top1_acc": float(correct.float().mean())}
                        for name, v in sig.items():
                            probes.append({**row0, "signal": name, "auroc": cr.binary_auroc(v.float().cpu(), correct)})
                        ln = log_norms(q_n, nc)
                        for name, feats in (("probe[cos]", [cos1]),
                                            ("probe[log nq, log nc]", ln),
                                            ("probe[log nq, log nc, cos]", ln + [cos1]),
                                            ("probe[eta]", [e]),
                                            ("probe[log nq, log nc, cos, eta]", ln + [cos1, e])):
                            probes.append({**row0, "signal": name, "auroc": cr.probe_oof(feats, correct)})

            # same top-1 pairs, norms of each encoder
            for direction, qt, ct in cr.DIRECTIONS:
                for sel_enc, rule in SELECTORS:
                    q_mu, _, kq = tw[sel_enc][qt]
                    c_mu, _, kc = tw[sel_enc][ct]
                    d = cr.details(cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image"), pos[direction], 1.0)
                    correct, top1 = d["rank"] == 1, d["top1"].to(cr.DEVICE)
                    for e in ("openclip", "vmf_clip"):
                        nq, nc = tw[e][qt][1], tw[e][ct][1][top1]
                        same.append({"dataset": label, "direction": direction, "selected_by": f"{sel_enc}/{rule}",
                                     "norms_of": e, "seed": seed, "auroc": cr.probe_oof(log_norms(nq, nc), correct)})
            del tw
            torch.cuda.empty_cache()
            print(f"[{label}] seed {seed} done", flush=True)
    cr.write_csv(PROBES_CSV, probes)
    cr.write_csv(SAME_CSV, same)


def macro(rows, **filters):
    """3-dataset macro average within each seed -> (mean, sd) over seeds."""
    per_seed = defaultdict(list)
    for r in rows:
        if all(r[k] == str(v) for k, v in filters.items()):
            per_seed[r["seed"]].append(float(r["auroc"]))
    vals = [np.mean(per_seed[str(s)]) for s in cr.SEEDS]
    assert all(len(per_seed[str(s)]) == len(cr.DATASETS) for s in cr.SEEDS), filters
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def report():
    probes, same = cr.read_csv(PROBES_CSV), cr.read_csv(SAME_CSV)

    print("\n=== Appendix A: out-of-fold probe AUROC for top-1 correctness "
          "(3-dataset macro-avg, mean over 3 seeds) ===")
    shown = (("cosine", "probe[cos]"), ("log nq, log nc", "probe[log nq, log nc]"),
             ("log nq, log nc, cosine", "probe[log nq, log nc, cos]"),
             ("log nq, log nc, cosine, eta", "probe[log nq, log nc, cos, eta]"),
             ("pair eta (no fitting)", "pair_eta"), ("entropy (no fitting)", "neg_entropy"))
    print(f"{'Probe inputs':<30}" + "".join(f"{b + ' ' + d.upper():>21}" for b in BLOCKS[:3] for d in ("i2t", "t2i")))
    for name, sig in shown:
        print(f"{name:<30}" + "".join(f"{macro(probes, block=b, direction=d, signal=sig)[0]:>21.3f}"
                                      for b in BLOCKS[:3] for d in ("i2t", "t2i")))

    print("\n-- all signals, mean±sd over seeds (incl. OpenCLIP + PPK)")
    signals = list(dict.fromkeys(r["signal"] for r in probes))
    for b in BLOCKS:
        print(f"  {b}")
        for sig in signals:
            cells = [macro(probes, block=b, direction=d, signal=sig) for d in ("i2t", "t2i")]
            print(f"    {sig:34s} i2t {cells[0][0]:.3f}±{cells[0][1]:.3f}  t2i {cells[1][0]:.3f}±{cells[1][1]:.3f}")

    # norm equivalence: kappa and raw norm have identical AUROC per (dataset, direction, block, seed)
    by = {(r["dataset"], r["direction"], r["block"], r["seed"], r["signal"]): float(r["auroc"]) for r in probes}
    gap = max(abs(by[k[:4] + (f"kappa_{s}",)] - by[k[:4] + (f"raw_norm_{s}",)])
              for k in by if k[4] == "kappa_q" for s in ("q", "c"))
    print(f"\nnorm equivalence: max |AUROC(kappa) - AUROC(raw norm)| over all cells = {gap:.2e}")
    oc, vm = (macro(probes, block=b, direction="i2t", signal="raw_norm_c")[0]
              for b in ("openclip/cosine", "vmf_clip/cosine"))
    print(f"candidate norm alone, I2T (cosine top-1): OpenCLIP {oc:.3f} -> vMF-CLIP {vm:.3f}")

    print("\n=== same top-1 pairs: (log n_q, log n_c) probe AUROC with each encoder's norms ===")
    for sel in ("openclip/cosine", "vmf_clip/cosine", "vmf_clip/ppk"):
        for d in ("i2t", "t2i"):
            cells = [macro(same, selected_by=sel, direction=d, norms_of=e) for e in ("openclip", "vmf_clip")]
            print(f"  pairs selected by {sel:16s} {d}: OpenCLIP norms {cells[0][0]:.3f}±{cells[0][1]:.3f} | "
                  f"vMF-CLIP norms {cells[1][0]:.3f}±{cells[1][1]:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute even if the CSVs exist")
    args = parser.parse_args()
    if cr.need_compute([PROBES_CSV, SAME_CSV], args.force):
        cr.check_logit_scales()
        compute()
    report()


if __name__ == "__main__":
    main()
