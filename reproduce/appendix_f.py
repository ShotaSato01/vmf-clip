#!/usr/bin/env python3
"""Appendix F (Figure Ap.3): temperature degrees of freedom during training.

One script for the whole artifact. Stage 1 extracts, for each seed and a fixed
epoch list, (a) the OpenCLIP baseline's global logit scale gamma straight from
the epoch checkpoints, and (b) the distribution of vMF-CLIP pair inverse
temperatures eta over a fixed sample of 1,000 CC3M-validation pairs at their
realized angles (plus the fork's frozen logit scale). Stage 2 renders
temp_evolution.png/.pdf.

Stage 1 is skipped when its CSVs already exist (pass --force to recompute).
Requires per-epoch checkpoints (--save-frequency 1, the training default).
Outputs go to outputs/figures/ (override: VMF_CLIP_FIGURES_DIR).

Usage (repo root): python reproduce/appendix_f.py [--force]
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "lib"
SRC = ROOT / "vMF_CLIP" / "src"
DATA_ROOT = Path(os.environ.get("VMF_CLIP_DATA_ROOT", ROOT / "data"))
OUT = Path(os.environ.get("VMF_CLIP_FIGURES_DIR", ROOT / "outputs" / "figures"))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(SRC))

DIM = 512
C0 = 0.3
ALPHA = (DIM - 1) / 2.0
N_PAIRS = 1000
EPOCHS = [1, 2, 3, 5, 7, 10, 14, 18, 22, 26, 30]
SEEDS = (0, 1, 2)

VMF_RUN = os.environ.get(
    "VMF_CLIP_SEED_RUN", str(ROOT / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}"))
OPENCLIP_RUN = os.environ.get(
    "VMF_CLIP_OPENCLIP_SEED_RUN", str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}"))


def checkpoint_logit_scale(path: Path) -> float:
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    state = ck.get("state_dict", ck)
    key = next(k for k in state if k.endswith("logit_scale"))
    return float(math.exp(float(state[key])))


# --------------------------------------------------------------------------
# Stage 1: gamma per epoch + eta bands per epoch (GPU for the eta part).
# --------------------------------------------------------------------------
def compute() -> None:
    import torch
    from PIL import Image
    import table1_ablation as ab

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    # (a) baseline gamma per epoch/seed
    gamma_rows = []
    for seed in SEEDS:
        for ep in EPOCHS:
            path = Path(OPENCLIP_RUN.format(seed=seed)) / "checkpoints" / f"epoch_{ep}.pt"
            gamma_rows.append([seed, ep, round(checkpoint_logit_scale(path), 4)])
            print(f"gamma seed{seed} epoch{ep}: {gamma_rows[-1][2]}", flush=True)
    with open(OUT / "temp_evolution_gamma.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["seed", "epoch", "gamma"])
        w.writerows(gamma_rows)

    # (b) vMF eta distribution per epoch/seed on fixed CC3M pairs
    def load_cc3m_pairs(n, shards=range(4)):
        done = []
        for sh in shards:
            pairs = {}
            with tarfile.open(DATA_ROOT / "cc3m" / f"cc3m-validation-{sh:04d}.tar") as t:
                for m in t:
                    key, ext = m.name.rsplit(".", 1)
                    if ext not in ("jpg", "txt"):
                        continue
                    d = pairs.setdefault(key, {})
                    data = t.extractfile(m).read()
                    if ext == "jpg":
                        d["img"] = data
                    else:
                        d["txt"] = data.decode("utf-8").strip()
            done += [(v["img"], v["txt"]) for v in pairs.values() if len(v) == 2]
            if len(done) >= n:
                break
        assert len(done) >= n, f"only {len(done)} pairs"
        return done[:n]

    def kap(nrm, b, eps=1e-6):
        c = (nrm / (nrm + b)).clamp(0, 1 - eps)
        return c * (DIM - c ** 2) / (1 - c ** 2)

    @torch.no_grad()
    def encode(model, pp, tok, pairs):
        im_mu, im_n = [], []
        for i in range(0, len(pairs), 128):
            ims = torch.stack([pp(Image.open(io.BytesIO(p[0])).convert("RGB")) for p in pairs[i:i + 128]])
            r = model.encode_image(ims.to(device), normalize=False).float()
            im_mu.append(torch.nn.functional.normalize(r, dim=-1).cpu())
            im_n.append(r.norm(dim=-1).cpu())
        tx_mu, tx_n = [], []
        caps = [p[1] for p in pairs]
        for i in range(0, len(caps), 256):
            r = model.encode_text(tok(caps[i:i + 256]).to(device), normalize=False).float()
            tx_mu.append(torch.nn.functional.normalize(r, dim=-1).cpu())
            tx_n.append(r.norm(dim=-1).cpu())
        return torch.cat(im_mu), torch.cat(im_n), torch.cat(tx_mu), torch.cat(tx_n)

    pairs = load_cc3m_pairs(N_PAIRS)
    print(f"loaded {len(pairs)} CC3M-val pairs", flush=True)
    for seed in SEEDS:
        ckpt_dir = Path(VMF_RUN.format(seed=seed)) / "checkpoints"
        rows = []
        for ep in EPOCHS:
            model, tok, pp, _, _, _ = ab.load_model(
                source_path=SRC, model_path=ab.resolve_checkpoint_path(str(ckpt_dir / f"epoch_{ep}.pt")),
                model_name_cli=None, device=device)
            model.eval()
            with torch.no_grad():
                im_mu, im_n, tx_mu, tx_n = encode(model, pp, tok, pairs)
            frozen_scale = checkpoint_logit_scale(ckpt_dir / f"epoch_{ep}.pt")
            del model
            torch.cuda.empty_cache() if device.type == "cuda" else None
            ratio = (1.0 - C0) / C0
            BI, BT = im_n.mean().item() * ratio, tx_n.mean().item() * ratio
            ki, kj = kap(im_n, BI), kap(tx_n, BT)
            cos_gt = (im_mu * tx_mu).sum(-1)
            rho2 = ki ** 2 + kj ** 2 + 2 * ki * kj * cos_gt
            import torch as _t
            eta = (ki * kj) / (ALPHA + _t.sqrt(ALPHA ** 2 + rho2))
            e = eta.numpy()
            q = np.percentile(e, [5, 25, 50, 75, 95])
            rows.append([ep, *[round(float(v), 4) for v in q], round(float(e.mean()), 4), round(float(e.std()), 4),
                         round(float(ki.mean()), 3), round(float(ki.std()), 3),
                         round(float(kj.mean()), 3), round(float(kj.std()), 3),
                         round(frozen_scale, 4)])
            print(f"  seed{seed} epoch {ep:2d}: eta p50={q[2]:.2f} [p5={q[0]:.2f}, p95={q[4]:.2f}]", flush=True)
        with open(OUT / f"temp_evolution_eta_seed{seed}.csv", "w", newline="") as fo:
            w = csv.writer(fo)
            w.writerow(["epoch", "eta_p5", "eta_p25", "eta_p50", "eta_p75", "eta_p95", "eta_mean", "eta_std",
                        "kappa_img_mean", "kappa_img_std", "kappa_txt_mean", "kappa_txt_std", "frozen_logit_scale"])
            w.writerows(rows)


# --------------------------------------------------------------------------
# Stage 2: render the figure.
# --------------------------------------------------------------------------
def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13.5,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11.5,
    })

    gamma = defaultdict(dict)
    for r in csv.DictReader(open(OUT / "temp_evolution_gamma.csv")):
        gamma[int(r["seed"])][int(r["epoch"])] = float(r["gamma"])
    eta = {s: list(csv.DictReader(open(OUT / f"temp_evolution_eta_seed{s}.csv"))) for s in SEEDS}

    epochs = sorted(gamma[SEEDS[0]])
    gamma_mean = np.array([np.mean([gamma[s][e] for s in SEEDS]) for e in epochs])

    def band(key):
        return np.array([
            np.mean([float(next(row for row in eta[s] if int(row["epoch"]) == e)[key]) for s in SEEDS])
            for e in epochs
        ])

    p5, p25, p50, p75, p95 = (band(k) for k in ("eta_p5", "eta_p25", "eta_p50", "eta_p75", "eta_p95"))
    frozen = np.mean([float(eta[s][0]["frozen_logit_scale"]) for s in SEEDS])

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(epochs, gamma_mean, "o-", color="#326B9B", lw=2,
            label=r"OpenCLIP global $\gamma$ (learned)")
    ax.axhline(frozen, color="#777777", ls="--", lw=1.6,
               label=f"vMF-CLIP global scale (frozen, {frozen:.1f})")
    ax.fill_between(epochs, p5, p95, color="#D66B4D", alpha=0.18, linewidth=0,
                    label=r"vMF-CLIP pair $\eta$ 5–95%")
    ax.fill_between(epochs, p25, p75, color="#D66B4D", alpha=0.35, linewidth=0,
                    label=r"vMF-CLIP pair $\eta$ 25–75%")
    ax.plot(epochs, p50, "s-", color="#D66B4D", lw=2, label=r"vMF-CLIP pair $\eta$ median")
    ax.set_xlabel("epoch")
    ax.set_ylabel("inverse temperature")
    ax.legend(frameon=False, loc="center right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    print(f"gamma {gamma_mean[0]:.1f} -> {gamma_mean[-1]:.1f}; "
          f"eta 5-95% width {p95[0] - p5[0]:.1f} -> {p95[-1] - p5[-1]:.1f}")

    fig.tight_layout()
    fig.savefig(OUT / "temp_evolution.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "temp_evolution.pdf", bbox_inches="tight", facecolor="white")
    print("saved", OUT / "temp_evolution.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="recompute stage 1 even if its CSVs exist")
    args = parser.parse_args()
    have_all = (OUT / "temp_evolution_gamma.csv").exists() and all(
        (OUT / f"temp_evolution_eta_seed{s}.csv").exists() for s in SEEDS)
    if args.force or not have_all:
        compute()
    else:
        print(f"stage 1 CSVs found in {OUT}; skipping compute (use --force to redo)")
    render()


if __name__ == "__main__":
    main()
