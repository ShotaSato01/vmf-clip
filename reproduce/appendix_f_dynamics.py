#!/usr/bin/env python3
"""Appendix F "Training Dynamics by Concentration": Table Ap. dynamics, the inverse-temperature-
by-quintile statement, and Figure Ap. dynamics (Fig_Appendix/kappa_epochs_reliability.pdf).

Stage 1 (GPU; needs PER-EPOCH checkpoints at epochs 1, 2, 5, 10, 20, 30 of the three vMF-CLIP and
three OpenCLIP seeds, i.e. training with --save-frequency 1, the launchers' default). For every
checkpoint, 12,000 held-out CC3M validation pairs (lib/cc3m_val_pairs.py) are encoded; kappa uses
c0 = 0.3 and this checkpoint's own mean norms on these pairs (the evaluation analogue of the
training-time EMA). The pairs are split into fixed training-size batches of 128 (torch.randperm,
seed 0; 93 batches = 11,904 pairs) and, per sample, the in-batch contrastive loss and top-1 hit
are stored for both query sides (model's own score: PPK for vMF-CLIP, gamma * cosine for
OpenCLIP), together with the stratifier (kappa for vMF-CLIP, raw norm for OpenCLIP) and the
positive-pair inverse temperature eta (Eq. 8).
  -> outputs/train_calib/camera_ready/dynamics_per_sample.npz   (keys "<encoder>|<seed>|<epoch>|<field>")

Stage 2 (CPU) from the npz:
  * dynamics_by_epoch.csv: per encoder / seed / epoch / query side, kappa (norm) 5/50/95%
    quantiles and, per quintile of the CURRENT epoch's kappa, mean loss, in-batch top-1 and
    positive eta -> "lowest text-concentration quintile receives an inverse temperature about
    10-20% smaller than the highest (39.1 vs 48.3 at epoch 10)";
  * dynamics_fixed_groups.csv: groups FIXED by vMF-CLIP's epoch-1 kappa quintile (per side and
    seed) and tracked in both models -> Table Ap. dynamics (lowest / highest quintile, epoch 1 / 30,
    mean over seeds).
Stage 3: the figure. Panel (a) = vMF-CLIP kappa median and 5-95% range per epoch (stage 2);
panels (b, c) = 10-bin reliability diagrams of the native top-1 probability, read from
outputs/train_calib/camera_ready/reliability_bins10.csv, which is produced by
reproduce/appendix_h_calibration.py (run it first; override the path with
VMF_CLIP_RELIABILITY_CSV). Figure -> outputs/figures/kappa_epochs_reliability.{pdf,png}.

Run directories: VMF_CLIP_SEED_RUN / VMF_CLIP_OPENCLIP_SEED_RUN (templates with {seed}; defaults
logs/vmf_clip_vit_b32_cc3m_c03_seed{seed}, logs/openclip_vit_b32_cc3m_baseline_seed{seed}), as
for reproduce/appendix_f.py. Stage 1 is skipped when the npz exists (--force recomputes);
--epochs / --seeds restrict stage 1 (a partial npz then only supports the matching rows).

Usage (repo root): python reproduce/appendix_f_dynamics.py [--force] [--npz PATH]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402

EPOCHS = (1, 2, 5, 10, 20, 30)
BATCH = 128
N_VAL = 12000
ENCODERS = ("vmf_clip", "openclip")
SIDES = ("text", "image")
NPZ = cr.OUT / "dynamics_per_sample.npz"
BY_EPOCH = cr.OUT / "dynamics_by_epoch.csv"
FIXED = cr.OUT / "dynamics_fixed_groups.csv"
RELIABILITY = Path(os.environ.get("VMF_CLIP_RELIABILITY_CSV", cr.OUT / "reliability_bins10.csv"))
FIG_DIR = Path(os.environ.get("VMF_CLIP_FIGURES_DIR", cr.ROOT / "outputs" / "figures"))
RUN = {
    "vmf_clip": os.environ.get("VMF_CLIP_SEED_RUN", str(cr.ROOT / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}")),
    "openclip": os.environ.get("VMF_CLIP_OPENCLIP_SEED_RUN",
                               str(cr.ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}")),
}


def used_indices():
    import torch
    perm = torch.randperm(N_VAL, generator=torch.Generator().manual_seed(0))
    return perm[: (N_VAL // BATCH) * BATCH]


# ---------------------------------------------------------------- stage 1
def stage_compute(npz, epochs, seeds):
    import torch
    import torch.nn.functional as F
    from cc3m_val_pairs import encode_cc3m_val

    dev = cr.DEVICE
    used = used_indices().to(dev)
    store = {}
    for encoder in ENCODERS:
        for seed in seeds:
            for ep in epochs:
                ckpt = Path(RUN[encoder].format(seed=seed)) / "checkpoints" / f"epoch_{ep}.pt"
                model, tok, pre, _, _, _ = cr.ab.load_model(source_path=cr.ROOT / "vMF_CLIP" / "src",
                                                            model_path=cr.ab.resolve_checkpoint_path(str(ckpt)),
                                                            model_name_cli=None, device=dev)
                model.eval()
                gamma = float(model.logit_scale.exp().clamp(max=100))
                zi, zt = encode_cc3m_val(model, tok, pre, dev, n=N_VAL)
                del model
                torch.cuda.empty_cache() if dev.type == "cuda" else None
                ni, nt = zi.norm(dim=-1), zt.norm(dim=-1)
                mi, mt = F.normalize(zi, dim=-1), F.normalize(zt, dim=-1)
                ki = cr.ab.norm_to_kappa(ni, float(ni.mean()), c0=cr.C0, d=cr.DIM)
                kt = cr.ab.norm_to_kappa(nt, float(nt.mean()), c0=cr.C0, d=cr.DIM)
                li, lt, ai, at = (torch.full((N_VAL,), float("nan"), device=dev) for _ in range(4))
                for s in range(0, len(used), BATCH):
                    idx = used[s:s + BATCH]
                    L = (cr.ppk_vmf_logits(mi[idx], mt[idx], ki[idx], kt[idx]) if encoder == "vmf_clip"
                         else gamma * mi[idx] @ mt[idx].T)
                    tgt = torch.arange(len(idx), device=dev)
                    li[idx] = F.cross_entropy(L, tgt, reduction="none")
                    lt[idx] = F.cross_entropy(L.T, tgt, reduction="none")
                    ai[idx] = (L.argmax(1) == tgt).float()
                    at[idx] = (L.T.argmax(1) == tgt).float()
                eta_pos = cr.eta(ki, kt, (mi * mt).sum(1))
                fields = {"loss_image": li, "loss_text": lt, "acc_image": ai, "acc_text": at,
                          "strat_image": ki if encoder == "vmf_clip" else ni,
                          "strat_text": kt if encoder == "vmf_clip" else nt, "eta_pos": eta_pos}
                for k, v in fields.items():
                    store[f"{encoder}|{seed}|{ep}|{k}"] = v.cpu().numpy()
                store[f"{encoder}|{seed}|{ep}|gamma"] = np.array(gamma)
                print(f"{encoder} seed{seed} epoch{ep}: text acc={float(at.nanmean()):.3f} "
                      f"image acc={float(ai.nanmean()):.3f}", flush=True)
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **store)
    print(f"wrote {npz}", flush=True)


# ---------------------------------------------------------------- stage 2
def stage_tables(npz):
    st = np.load(npz)
    keys = set(st.files)
    present = sorted({(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])) for k in keys})
    valid = np.zeros(N_VAL, bool)
    valid[used_indices().numpy()] = True

    by_epoch = []
    for encoder, seed, ep in present:
        for side in SIDES:
            strat = st[f"{encoder}|{seed}|{ep}|strat_{side}"][valid]
            loss = st[f"{encoder}|{seed}|{ep}|loss_{side}"][valid]
            acc = st[f"{encoder}|{seed}|{ep}|acc_{side}"][valid]
            eta_key = f"{encoder}|{seed}|{ep}|eta_pos"
            eta = st[eta_key][valid] if eta_key in keys else np.full(valid.sum(), np.nan)
            q = np.digitize(strat, np.quantile(strat, [0.2, 0.4, 0.6, 0.8]))
            q05, q50, q95 = np.quantile(strat, [0.05, 0.5, 0.95])
            for b in range(5):
                m = q == b
                by_epoch.append({"encoder": encoder, "seed": seed, "epoch": ep, "query_side": side, "quintile": b + 1,
                                 "strat_q05": q05, "strat_median": q50, "strat_q95": q95,
                                 "loss": loss[m].mean(), "batch_top1": acc[m].mean(), "eta_pos": eta[m].mean()})
    cr.write_csv(BY_EPOCH, by_epoch)

    fixed = []
    for encoder, seed, ep in present:
        anchor = f"vmf_clip|{seed}|1|strat_{{}}"
        if f"{anchor.format('text')}" not in keys:
            continue
        for side in SIDES:
            strat = st[anchor.format(side)]
            acc_all = st[f"{encoder}|{seed}|{ep}|acc_{side}"]
            ok = ~np.isnan(acc_all)
            q = np.digitize(strat, np.quantile(strat[ok], [0.2, 0.4, 0.6, 0.8]))
            for b in range(5):
                m = ok & (q == b)
                fixed.append({"encoder": encoder, "seed": seed, "epoch": ep, "query_side": side, "quintile": b + 1,
                              "batch_top1": acc_all[m].mean(),
                              "loss": st[f"{encoder}|{seed}|{ep}|loss_{side}"][m].mean()})
    if fixed:
        cr.write_csv(FIXED, fixed)
    elif FIXED.exists():  # npz without vMF-CLIP epoch-1 entries: drop a stale table
        FIXED.unlink()


def report():
    import pandas as pd
    e = pd.read_csv(BY_EPOCH)
    v = e[(e.encoder == "vmf_clip") & (e.query_side == "text")].groupby(["epoch", "quintile"]).eta_pos.mean().unstack()
    if v.notna().any().any():
        print("\n=== vMF-CLIP positive-pair eta by text-kappa quintile (current-epoch quintiles, mean over seeds) ===")
        for ep, row in v.iterrows():
            print(f"  epoch {ep:2d}: " + " ".join(f"Q{q}={row[q]:.1f}" for q in row.index)
                  + f"   (Q1/Q5 = {row[1] / row[5]:.3f})")
    if FIXED.exists():
        f = pd.read_csv(FIXED).groupby(["query_side", "encoder", "epoch", "quintile"]).batch_top1.mean()
        print("\n=== Table Ap. dynamics: in-batch top-1 of groups fixed by vMF-CLIP epoch-1 kappa quintile "
              "(mean over seeds) ===")
        print(f"{'Query':6s} {'Model':9s} {'low ep1':>8s} {'low ep30':>9s} {'high ep1':>9s} {'high ep30':>10s}")
        for side in SIDES:
            for enc, lab in (("vmf_clip", "vMF-CLIP"), ("openclip", "OpenCLIP")):
                try:
                    cells = [f[(side, enc, ep, q)] for q, ep in ((1, 1), (1, 30), (5, 1), (5, 30))]
                except KeyError:
                    continue
                print(f"{side:6s} {lab:9s} {cells[0]:8.3f} {cells[1]:9.3f} {cells[2]:9.3f} {cells[3]:10.3f}")


# ---------------------------------------------------------------- stage 3
def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    if not RELIABILITY.exists():
        print(f"[figure skipped] {RELIABILITY} not found: run reproduce/appendix_h_calibration.py first")
        return
    d = pd.read_csv(BY_EPOCH)
    d = d[d.encoder == "vmf_clip"].groupby(["query_side", "epoch"])[["strat_q05", "strat_median", "strat_q95"]] \
        .mean().reset_index()
    r = pd.read_csv(RELIABILITY).dropna(subset=["conf"])
    r["sc"], r["sa"] = r.conf * r.n, r.acc * r.n

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    cols = {"text": "#1f6fb4", "image": "#d1622b"}
    for side in SIDES:
        g = d[d.query_side == side]
        ax[0].fill_between(g.epoch, g.strat_q05, g.strat_q95, color=cols[side], alpha=0.18, lw=0)
        ax[0].plot(g.epoch, g.strat_median, color=cols[side], marker="o", ms=3, lw=1.2, label=f"{side} (median, 5–95%)")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel(r"$\kappa$ (CC3M validation)")
    ax[0].set_title(r"(a) vMF-CLIP $\kappa$ quantiles", fontsize=8)
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    blocks = {"openclip/cosine": ("OpenCLIP (cosine)", "#555555", "s"), "vmf_clip/ppk": ("vMF-CLIP (PPK)", "#1f6fb4", "o")}
    for k, direction in enumerate(("i2t", "t2i")):
        a = ax[k + 1]
        a.plot([0, 1], [0, 1], ls="--", color="#999999", lw=0.8)
        for b, (lab, c, m) in blocks.items():
            g = r[(r.block == b) & (r.direction == direction)].groupby("bin")[["n", "sc", "sa"]].sum()
            g = g[g.n >= 30]  # bins with fewer than 30 queries omitted
            a.plot(g.sc / g.n, g.sa / g.n, marker=m, ms=3, lw=1.2, color=c, label=lab)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.set_xlabel("native top-1 probability")
        a.set_title(f"({'bc'[k]}) reliability, {direction.upper()}", fontsize=8)
        if k == 0:
            a.set_ylabel("top-1 accuracy")
            a.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"kappa_epochs_reliability.{ext}", bbox_inches="tight", dpi=200)
    print("saved", FIG_DIR / "kappa_epochs_reliability.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute stage 1 even if the npz exists")
    ap.add_argument("--npz", type=Path, default=NPZ, help="per-sample store (stage 1 output / stage 2 input)")
    ap.add_argument("--epochs", type=int, nargs="+", default=list(EPOCHS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cr.SEEDS))
    args = ap.parse_args()
    if args.force or not args.npz.exists():
        stage_compute(args.npz, args.epochs, args.seeds)
    else:
        print(f"[skip] {args.npz} exists (pass --force to recompute)")
    stage_tables(args.npz)
    report()
    render()


if __name__ == "__main__":
    main()
