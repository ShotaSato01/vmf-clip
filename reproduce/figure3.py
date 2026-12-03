#!/usr/bin/env python3
"""Figure 3: the norm-to-temperature chain (COCO T2I, 3 seeds, train-calib).

One script for the whole artifact. Stage 1 computes, from the shared embedding
cache (built by reproduce/prepare.py) and the CC3M calibration anchors, the
per-query chain CSVs per seed:
  precision_per_query_train_calib_seed{N}.csv, entropy_per_query_etabar_train_calib_seed{N}.csv,
  chain_theory_curve_train_calib_seed{N}.csv, entropy_sign_train_calib_seed{N}.csv
    (the "dH/d(eta_bar) < 0 for every query" claim is printed here).
Stage 2 renders the 3-panel figure fig3_chain.png/.pdf.

Stage 1 is skipped when its CSVs already exist (delete them or pass --force to
recompute). Outputs go to outputs/train_calib/ (override: VMF_CLIP_RESULTS_DIR).

Usage (repo root): python reproduce/figure3.py [--force]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "lib"
SRC = ROOT / "vMF_CLIP" / "src"
CACHE = Path(os.environ.get("VMF_CLIP_CACHE_DIR", ROOT / "outputs" / "table2_confidence" / "embedding_cache"))
CALIB = ROOT / "results" / "calibration"
OUT = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "train_calib"))

os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(SRC))

C0 = 0.3
DIM = 512
ALPHA = (DIM - 1) / 2.0
N_GRID = 24
SEEDS = (0, 1, 2)
CACHE_STEM = "vmf_clip_vit_b32_cc3m_c03_seed{seed}"


# --------------------------------------------------------------------------
# Stage 1: per-query chain quantities from the embedding cache (GPU).
# --------------------------------------------------------------------------
def compute() -> None:
    import torch
    import retrieval_base as base
    import table1_ablation as ab
    from norm_analysis import default_split_for_data
    from vmf_clip.loss import ppk_vmf_logits

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def ell(x):
        q = torch.sqrt(torch.as_tensor(ALPHA, device=x.device, dtype=x.dtype) ** 2 + x ** 2)
        return -(q - ALPHA * torch.log(ALPHA + q))

    def r_d(x):
        return x / (ALPHA + torch.sqrt(ALPHA ** 2 + x ** 2))

    def load_cache(seed: int):
        stem = CACHE_STEM.format(seed=seed)
        hits = [p for p in glob.glob(str(CACHE / f"{stem}_epoch_30_*_coco_all.pt")) if "mcd" not in p]
        assert len(hits) == 1, (hits, "run reproduce/prepare.py first")
        return torch.load(hits[0], map_location="cpu", weights_only=False)

    data_root = Path(os.environ["VMF_CLIP_DATA_ROOT"])
    records = base.load_records(str(data_root / "coco"), default_split_for_data("coco"))
    _, image_to_text, _ = base.build_ground_truth(records)
    first_caption = torch.tensor([min(s) for s in image_to_text], dtype=torch.long)
    n = len(records)
    correct = torch.arange(n, device=device)
    OUT.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for seed in SEEDS:
            anchor = json.loads((CALIB / f"cc3m_norms_vmf_seed{seed}.json").read_text())
            img_ref, txt_ref = anchor["cc3m_mean_img_norm"], anchor["cc3m_mean_txt_norm"]
            payload = load_cache(seed)
            im_mu = payload["image_mu"].float().to(device)
            tx_mu = payload["text_mu"].float()[first_caption].to(device)
            im_n = payload["image_norm"].float()
            tx_n = payload["text_norm"].float()[first_caption]

            ki = ab.norm_to_kappa(im_n, img_ref, c0=C0, d=DIM).to(device)
            kj = ab.norm_to_kappa(tx_n, txt_ref, c0=C0, d=DIM).to(device)
            print(f"seed{seed}: kappa_img mean={float(ki.mean()):.2f} kappa_txt mean={float(kj.mean()):.2f}", flush=True)

            # realized quantities
            ppk = ppk_vmf_logits(im_mu, tx_mu, ki, kj).T          # [query, gallery]
            cos = tx_mu @ im_mu.T
            probs = torch.softmax(ppk, 1)
            H = -(probs * probs.clamp_min(1e-12).log()).sum(1).cpu()
            rank = (ppk.argsort(1, descending=True) == correct[:, None]).float().argmax(1).cpu()
            hit10 = (rank < 10).float()
            kj_c, ki_r = kj[:, None], ki[None, :]
            rho = torch.sqrt(kj_c ** 2 + ki_r ** 2 + 2 * kj_c * ki_r * cos)
            eta = (kj_c * ki_r) / (ALPHA + torch.sqrt(ALPHA ** 2 + rho ** 2))
            eta_bar = eta.mean(1).cpu()
            eta_gt = eta[correct, correct].cpu()

            qn = tx_n.numpy()
            with open(OUT / f"entropy_per_query_etabar_train_calib_seed{seed}.csv", "w", newline="") as fo:
                w = csv.writer(fo)
                w.writerow(["query_idx", "query_norm", "kappa_q", "eta_gt_realized", "eta_bar_q",
                            "entropy_ppk", "hit10_ppk", "rank_ppk"])
                for i in range(n):
                    w.writerow([i, round(float(qn[i]), 5), round(float(kj[i]), 3), round(float(eta_gt[i]), 4),
                                round(float(eta_bar[i]), 4), round(float(H[i]), 4), int(hit10[i]), int(rank[i])])

            with open(OUT / f"precision_per_query_train_calib_seed{seed}.csv", "w", newline="") as fo:
                w = csv.writer(fo)
                w.writerow(["kappa_q", "kappa_gt", "eta_gt"])
                for i in range(n):
                    w.writerow([round(float(kj[i]), 4), round(float(ki[i]), 4), round(float(eta_gt[i]), 5)])

            r = float(np.corrcoef(eta_bar.numpy(), H.numpy())[0, 1])
            print(f"  pearson(eta_bar,H)={r:.4f}  R@10={float(hit10.mean()):.4f}", flush=True)

            # per-query entropy-derivative sign check, in the paper's
            # reparameterized form dH/d(eta_bar_q) = (dH/dkq) / (d(eta_bar_q)/dkq)
            # (Technical Supplement, Eq. for the entropy response).
            sdot = -r_d(kj_c).expand_as(rho) + r_d(rho) * (kj_c + ki_r * cos) / rho
            Es = (probs * ppk).sum(1, keepdim=True)
            Ed = (probs * sdot).sum(1, keepdim=True)
            cov = (probs * (ppk - Es) * (sdot - Ed)).sum(1)
            dH = -cov
            # d(eta_i)/dkq = kc [ (alpha+S) S - kq (kq + kc cos) ] / [ S (alpha+S)^2 ],
            # with S = sqrt(alpha^2 + rho^2); gallery mean gives d(eta_bar_q)/dkq.
            S = torch.sqrt(ALPHA ** 2 + rho ** 2)
            deta = ki_r * ((ALPHA + S) * S - kj_c * (kj_c + ki_r * cos)) / (S * (ALPHA + S) ** 2)
            deta_bar = deta.mean(1)
            dH_deta = dH / deta_bar
            print(f"  queries with d(eta_bar_q)/dkq > 0: {float((deta_bar > 0).float().mean()) * 100:.2f}%", flush=True)
            print(f"  queries with dH/d(eta_bar_q) < 0: {float((dH_deta < 0).float().mean()) * 100:.2f}%", flush=True)
            with open(OUT / f"entropy_sign_train_calib_seed{seed}.csv", "w", newline="") as fo:
                w = csv.writer(fo)
                w.writerow(["query_idx", "kappa_q", "cov", "dH_dkq", "deta_bar_dkq", "dH_deta_bar"])
                for i in range(n):
                    w.writerow([i, round(float(kj[i]), 3), float(cov[i]), float(dH[i]),
                                float(deta_bar[i]), float(dH_deta[i])])
            del eta, sdot, deta, probs, ppk
            torch.cuda.empty_cache() if device.type == "cuda" else None

            # idealized theory curve (common candidate concentration)
            kc = ki.mean()
            kq_grid = torch.linspace(float(kj.quantile(0.01)), float(kj.quantile(0.99)), N_GRID)
            rows = []
            for kq in kq_grid:
                kq = kq.to(device)
                rho_g = torch.sqrt(kq ** 2 + kc ** 2 + 2 * kq * kc * cos)
                s = -ell(rho_g)
                p = torch.softmax(s, 1)
                Hg = -(p * p.clamp_min(1e-12).log()).sum(1)
                eta_g = (kq * kc) / (ALPHA + torch.sqrt(ALPHA ** 2 + rho_g ** 2))
                rows.append([float(kq), float(eta_g.mean(1).mean()), float(Hg.mean())])
                del rho_g, s, p, eta_g
            with open(OUT / f"chain_theory_curve_train_calib_seed{seed}.csv", "w", newline="") as fo:
                w = csv.writer(fo)
                w.writerow(["kappa_q", "eta_bar_mean", "H_mean"])
                w.writerows(rows)
            del cos, rho
            torch.cuda.empty_cache() if device.type == "cuda" else None


# --------------------------------------------------------------------------
# Stage 2: render the 3-panel figure from the CSVs.
# --------------------------------------------------------------------------
def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 19,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 15})
    seed_colors = {0: "#1f77b4", 1: "#2ca02c", 2: "#ff7f0e"}
    rng = np.random.default_rng(0)
    n_scatter = 1000

    def read(path, keys):
        rows = list(csv.DictReader(open(path)))
        return {k: np.array([float(r[k]) for r in rows]) for k in keys}

    prec = {s: read(OUT / f"precision_per_query_train_calib_seed{s}.csv", ["kappa_q", "kappa_gt", "eta_gt"]) for s in SEEDS}
    eb = {s: read(OUT / f"entropy_per_query_etabar_train_calib_seed{s}.csv", ["eta_bar_q", "entropy_ppk", "hit10_ppk"]) for s in SEEDS}
    thr = {s: read(OUT / f"chain_theory_curve_train_calib_seed{s}.csv", ["kappa_q", "eta_bar_mean", "H_mean"]) for s in SEEDS}

    fig, ax = plt.subplots(1, 3, figsize=(16.8, 4.6))

    # panel 1: eta heatmap over (kappa_txt, kappa_img)
    p = ax[0]
    kt = np.concatenate([prec[s]["kappa_q"] for s in SEEDS])
    kim = np.concatenate([prec[s]["kappa_gt"] for s in SEEDS])
    ee = np.concatenate([prec[s]["eta_gt"] for s in SEEDS])
    qq = kt * kim / ee - ALPHA
    cosr = ((qq ** 2 - ALPHA ** 2) - kt ** 2 - kim ** 2) / (2 * kt * kim)
    cbar_mean = float(np.mean(cosr))
    NB = 24
    xe = np.quantile(kt, np.linspace(0.005, 0.995, NB + 1)); ye = np.quantile(kim, np.linspace(0.005, 0.995, NB + 1))
    Hm = np.full((NB, NB), np.nan)
    ix = np.clip(np.digitize(kt, xe[1:-1]), 0, NB - 1); iy = np.clip(np.digitize(kim, ye[1:-1]), 0, NB - 1)
    for a_ in range(NB):
        for b_ in range(NB):
            m = (ix == a_) & (iy == b_)
            if m.sum() >= 3:
                Hm[b_, a_] = ee[m].mean()
    pc = p.pcolormesh(xe, ye, np.ma.masked_invalid(Hm), cmap="viridis", shading="auto")
    cb0 = fig.colorbar(pc, ax=p, pad=0.02); cb0.set_label(r"realized $\eta$", fontsize=17)
    gx = np.linspace(xe[0], xe[-1], 120); gy = np.linspace(ye[0], ye[-1], 120)
    GX, GY = np.meshgrid(gx, gy)
    RHO = np.sqrt(GX ** 2 + GY ** 2 + 2 * GX * GY * cbar_mean)
    ETA_TH = GX * GY / (ALPHA + np.sqrt(ALPHA ** 2 + RHO ** 2))
    p.contour(GX, GY, ETA_TH, levels=6, colors="w", linewidths=1.2, alpha=0.9)
    p.set_xlabel(r"text concentration  $\kappa^{\mathrm{txt}}$")
    p.set_ylabel(r"image concentration  $\kappa^{\mathrm{img}}$")
    p.set_title("(1) $\\kappa \\to \\eta$  (Eq. 8)")

    # panel 2: eta_bar -> H with theory curve
    a = ax[1]
    r2s = [float(np.corrcoef(eb[s]["eta_bar_q"], eb[s]["entropy_ppk"])[0, 1]) for s in SEEDS]
    edges = np.quantile(np.concatenate([eb[s]["eta_bar_q"] for s in SEEDS]), np.linspace(0, 1, 11))
    xs_all, ys_all = [], []
    for s in SEEDS:
        x, y = eb[s]["eta_bar_q"], eb[s]["entropy_ppk"]
        i2 = rng.choice(x.shape[0], size=min(n_scatter, x.shape[0]), replace=False)
        a.scatter(x[i2], y[i2], s=5, alpha=0.18, c=seed_colors[s], rasterized=True)
        xs, ys = np.full(10, np.nan), np.full(10, np.nan)
        for k in range(10):
            m = (x >= edges[k]) & (x <= edges[k + 1] if k == 9 else x < edges[k + 1])
            if m.sum() > 5:
                xs[k], ys[k] = x[m].mean(), y[m].mean()
        xs_all.append(xs); ys_all.append(ys)
    xs_all = np.array(xs_all); ys_all = np.array(ys_all)
    xm, ym = np.nanmean(xs_all, 0), np.nanmean(ys_all, 0)
    ysd = np.nanstd(ys_all, 0, ddof=1)
    good = ~np.isnan(xm)
    a.fill_between(xm[good], (ym - ysd)[good], (ym + ysd)[good], color="k", alpha=0.25, linewidth=0)
    a.plot(xm[good], ym[good], "o-", c="k", lw=2, label="binned mean")
    tx = np.mean([thr[s]["eta_bar_mean"] for s in SEEDS], 0)
    ty = np.mean([thr[s]["H_mean"] for s in SEEDS], 0)
    a.plot(tx, ty, "--", c="#d1495b", lw=3, label="Eq. 10 prediction")
    a.set_xlabel(r"query inverse temp.  $\bar\eta_q$")
    a.set_ylabel(r"predictive entropy  $H$")
    a.set_title("(2) $\\bar\\eta_q \\to H$  (Eq. 10)")
    a.legend(loc="upper right", framealpha=0.9)

    # panel 3: H -> R@10
    b = ax[2]
    edges3 = np.quantile(np.concatenate([eb[s]["entropy_ppk"] for s in SEEDS]), np.linspace(0, 1, 9))
    xs_all, ys_all = [], []
    for s in SEEDS:
        x, y = eb[s]["entropy_ppk"], eb[s]["hit10_ppk"]
        xs, ys = np.full(8, np.nan), np.full(8, np.nan)
        for k in range(8):
            m = (x >= edges3[k]) & (x <= edges3[k + 1] if k == 7 else x < edges3[k + 1])
            if m.sum() > 5:
                xs[k], ys[k] = x[m].mean(), y[m].mean()
        xs_all.append(xs); ys_all.append(ys)
    xs_all = np.array(xs_all); ys_all = np.array(ys_all)
    xm3, ym3 = np.nanmean(xs_all, 0), np.nanmean(ys_all, 0)
    ysd3 = np.nanstd(ys_all, 0, ddof=1)
    good3 = ~np.isnan(xm3)
    b.fill_between(xm3[good3], (ym3 - ysd3)[good3], (ym3 + ysd3)[good3], color="#d1495b", alpha=0.25, linewidth=0)
    b.plot(xm3[good3], ym3[good3], "o-", c="#d1495b", lw=2)
    b.set_xlabel(r"predictive entropy  $H$")
    b.set_ylabel("R@10")
    b.set_title("(3) $H \\to$ R@10  (empirical)")

    fig.tight_layout()
    fig.savefig(OUT / "fig3_chain.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT / "fig3_chain.pdf", bbox_inches="tight")
    mono = all(ym[good][i] >= ym[good][i + 1] for i in range(good.sum() - 1))
    print(f"saved fig3_chain.png/.pdf | r2={np.mean(r2s):+.3f} binned-mono={mono} | "
          f"R@10 {np.nanmax(ym3):.2f}->{np.nanmin(ym3):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recompute stage 1 even if its CSVs exist")
    args = parser.parse_args()
    have_all = all((OUT / f"{stem}_train_calib_seed{s}.csv").exists()
                   for s in SEEDS
                   for stem in ("precision_per_query", "entropy_per_query_etabar", "chain_theory_curve"))
    if args.force or not have_all:
        compute()
    else:
        print(f"stage 1 CSVs found in {OUT}; skipping compute (use --force to redo)")
    render()


if __name__ == "__main__":
    main()
