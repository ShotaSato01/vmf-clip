#!/usr/bin/env python3
"""Appendix H "Calibration and Selective Prediction" (Table Ap. calibration) + the 10-bin
reliability-diagram data of the native top-1 probability.

From the embedding cache (reproduce/prepare.py), CC3M calibration, for each block (OpenCLIP
cosine, vMF-CLIP cosine, vMF-CLIP PPK), dataset, direction and seed:

  * native confidence = top-1 softmax probability of the retrieval distribution itself (cosine
    at the model's trained logit scale, PPK at scale 1): accuracy, mean confidence,
    over-confidence (conf - acc), ECE (15 bins), Brier, AUROC, AUPRC, AURC;
  * every verification signal (top-1 prob, -entropy, margin, pair eta, top-1 cosine) mapped to a
    probability by Platt scaling with 2-fold cross-fitting, in two variants:
      platt_2fold          random query halves (the table);
      platt_2fold_grouped  halves split by IMAGE, so pairs of one image never span the fit and
                           evaluation halves (T2I captions grouped by their ground-truth image;
                           the "also when the folds are split by image" ECE check);
    AUPRC / AURC are rank-based and computed on the raw signal (Platt-invariant);
  * reliability bins (10 equal-width) of the native top-1 probability (Appendix figure data).

Outputs (outputs/train_calib/camera_ready/): calibration_per_seed.csv,
reliability_bins10.csv. The compute stage is skipped when both exist (--force recomputes).

Usage (repo root): python reproduce/appendix_h_calibration.py [--force]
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

CALIB_CSV = cr.OUT / "calibration_per_seed.csv"
BINS_CSV = cr.OUT / "reliability_bins10.csv"
N_BINS = 15             # ECE bins
N_BINS_RELIABILITY = 10  # reliability-diagram bins
BLOCKS = ("openclip/cosine", "vmf_clip/cosine", "vmf_clip/ppk")
METRICS = ("accuracy", "mean_conf", "overconfidence", "ece", "brier", "auroc", "auprc", "aurc")


def bin_index(conf, n_bins):
    edges = np.linspace(0, 1, n_bins + 1)
    return np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)


def ece(conf, correct, n_bins=N_BINS):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    idx = bin_index(conf, n_bins)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def bins(conf, correct, n_bins):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    idx = bin_index(conf, n_bins)
    return [(b, int((idx == b).sum()), float(conf[idx == b].mean()) if (idx == b).any() else np.nan,
             float(correct[idx == b].mean()) if (idx == b).any() else np.nan) for b in range(n_bins)]


def auprc(conf, correct):
    order = np.argsort(-np.asarray(conf))
    y = np.asarray(correct, float)[order]
    prec = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def aurc(conf, correct):
    order = np.argsort(-np.asarray(conf))
    err = 1 - np.asarray(correct, float)[order]
    return float((np.cumsum(err) / np.arange(1, len(err) + 1)).mean())


def platt_crossfit(signal, correct, groups=None, seed=0):
    """Platt scaling with 2-fold cross-fitting; groups=None splits queries at random."""
    x = torch.as_tensor(np.asarray(signal, float)).double()
    y = torch.as_tensor(np.asarray(correct, bool))
    g = torch.Generator().manual_seed(seed)
    if groups is None:
        perm = torch.randperm(len(x), generator=g)
        halves = [perm[: len(x) // 2], perm[len(x) // 2:]]
    else:
        groups = torch.as_tensor(np.asarray(groups)).long()
        uniq = torch.unique(groups)
        pick = uniq[torch.randperm(len(uniq), generator=g)[: len(uniq) // 2]]
        first = torch.isin(groups, pick)
        halves = [torch.where(first)[0], torch.where(~first)[0]]
    out = torch.empty(len(x), dtype=torch.float64)
    for tr, te in ((halves[0], halves[1]), (halves[1], halves[0])):
        m, s = x[tr].mean(), x[tr].std().clamp_min(1e-12)
        w = cr._fit_logistic_regression(((x[tr] - m) / s)[:, None], y[tr], weight_decay=0.0, max_iter=100)
        out[te] = torch.sigmoid(((x[te] - m) / s) * w[0] + w[1])
    return out.numpy()


def metrics(prob, correct, rank_signal):
    return {"mean_conf": float(prob.mean()), "overconfidence": float(prob.mean() - correct.mean()),
            "ece": ece(prob, correct), "brier": float(((prob - correct) ** 2).mean()),
            "auroc": cr.binary_auroc(torch.as_tensor(prob), torch.as_tensor(correct)),
            "auprc": auprc(rank_signal, correct), "aurc": aurc(rank_signal, correct)}


@torch.no_grad()
def compute():
    rows, bin_rows = [], []
    for label, pos in cr.iter_datasets():
        for seed in cr.SEEDS:
            for encoder in ("openclip", "vmf_clip"):
                tw = cr.towers(encoder, seed, label)
                rules = ("cosine",) if encoder == "openclip" else ("cosine", "ppk")
                for direction, qt, ct in cr.DIRECTIONS:
                    q_mu, _, kq = tw[qt]
                    c_mu, _, kc = tw[ct]
                    # caption -> its ground-truth image for the grouped split (I2T: one group per image)
                    groups = (torch.arange(q_mu.shape[0]) if direction == "i2t"
                              else pos[direction][:, 0].cpu())
                    for rule in rules:
                        S = cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image")
                        scale = cr.LOGIT_SCALE[(encoder, seed)] if rule == "cosine" else 1.0
                        d = cr.details(S, pos[direction], scale)
                        top1_prob = torch.softmax(S * scale, 1).max(1).values.cpu().numpy()
                        del S
                        correct = (d["rank"] == 1).numpy()
                        top1 = d["top1"].to(cr.DEVICE)
                        cos1 = (q_mu * c_mu[top1]).sum(1)
                        e = cr.eta(kq, kc[top1], cos1)
                        base_row = {"dataset": label, "direction": direction, "block": f"{encoder}/{rule}",
                                    "seed": seed, "accuracy": float(correct.mean())}
                        rows.append({**base_row, "signal": "native_top1_prob", "calibration": "none",
                                     **metrics(top1_prob, correct, top1_prob)})
                        for b, n, c, a in bins(top1_prob, correct, N_BINS_RELIABILITY):
                            bin_rows.append({**{k: base_row[k] for k in ("dataset", "direction", "block", "seed")},
                                             "bin": b, "n": n, "conf": c, "acc": a})
                        signals = {"top1_prob": top1_prob, "neg_entropy": -d["H"].numpy(),
                                   "margin": d["margin"].numpy(), "pair_eta": e.cpu().numpy(),
                                   "top1_cos": cos1.cpu().numpy()}
                        for name, sig in signals.items():
                            for cal, grp in (("platt_2fold", None), ("platt_2fold_grouped", groups)):
                                prob = platt_crossfit(sig, correct, grp)
                                rows.append({**base_row, "signal": name, "calibration": cal,
                                             **metrics(prob, correct, sig)})
                del tw
                torch.cuda.empty_cache()
            print(f"[{label}] seed {seed} done", flush=True)
    cr.write_csv(CALIB_CSV, rows)
    cr.write_csv(BINS_CSV, bin_rows)


def report():
    rows = cr.read_csv(CALIB_CSV)
    agg = defaultdict(list)
    for r in rows:
        agg[(r["block"], r["signal"], r["calibration"], r["direction"], r["seed"])].append(r)

    def val(block, sig, cal, direction, key):
        """3-dataset macro-average within each seed, then mean over seeds."""
        return float(np.mean([np.mean([float(r[key]) for r in agg[(block, sig, cal, direction, str(s))]])
                              for s in cr.SEEDS]))

    def pair(block, sig, cal, key, signed=False):
        f = "{:+.3f}" if signed else "{:.3f}"
        return "/".join(f.format(val(block, sig, cal, d, key)) for d in ("i2t", "t2i"))

    print("\n=== Table Ap. calibration (I2T/T2I, 3-dataset macro-avg, mean over 3 seeds) ===")
    print(f"{'Block':<17}{'accuracy':>12}{'confidence':>12}{'conf-acc':>14}{'AUPRC ent':>12}{'AUPRC eta':>12}"
          f"{'AURC ent':>12}{'AURC eta':>12}")
    for block in BLOCKS:
        print(f"{block:<17}{pair(block, 'native_top1_prob', 'none', 'accuracy'):>12}"
              f"{pair(block, 'native_top1_prob', 'none', 'mean_conf'):>12}"
              f"{pair(block, 'native_top1_prob', 'none', 'overconfidence', signed=True):>14}"
              f"{pair(block, 'neg_entropy', 'platt_2fold', 'auprc'):>12}{pair(block, 'pair_eta', 'platt_2fold', 'auprc'):>12}"
              f"{pair(block, 'neg_entropy', 'platt_2fold', 'aurc'):>12}{pair(block, 'pair_eta', 'platt_2fold', 'aurc'):>12}")

    for cal in ("platt_2fold", "platt_2fold_grouped"):
        worst = max(((val(b, s, cal, d, "ece"), b, s, d) for b in BLOCKS
                     for s in ("top1_prob", "neg_entropy", "margin", "pair_eta", "top1_cos") for d in ("i2t", "t2i")))
        print(f"max ECE after Platt scaling ({cal}): {worst[0]:.4f}  ({worst[1]}, {worst[2]}, {worst[3]})")

    print("\n-- full detail: acc | mean_conf | overconf | ECE | Brier | AUROC | AUPRC | AURC")
    for block in BLOCKS:
        print(f"  {block}")
        for sig, cal in (("native_top1_prob", "none"), ("top1_prob", "platt_2fold"), ("neg_entropy", "platt_2fold"),
                         ("margin", "platt_2fold"), ("pair_eta", "platt_2fold"), ("top1_cos", "platt_2fold")):
            for d in ("i2t", "t2i"):
                print(f"    {sig:17s}{'(native)' if cal == 'none' else '(platt) ':9s}{d} "
                      + " ".join(f"{val(block, sig, cal, d, k):.4f}" for k in METRICS))
    print(f"\nreliability-diagram bins (10 bins, native top-1 probability): {BINS_CSV}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="recompute even if the CSVs exist")
    args = parser.parse_args()
    if cr.need_compute([CALIB_CSV, BINS_CSV], args.force):
        cr.check_logit_scales()
        compute()
    report()


if __name__ == "__main__":
    main()
