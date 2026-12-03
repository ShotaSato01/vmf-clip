#!/usr/bin/env python3
"""ProbVLM, stabilized (Appendix H): post-hoc adapter on frozen OpenCLIP embeddings.

ProbVLM (Upadhyay et al., ICCV'23) learns, on top of a frozen encoder, a per-modality MLP adapter that
predicts a generalized-Gaussian (mean, 1/alpha, beta) for each embedding. The adapter architecture is the
one in lib/table2_confidence_core.ProbVLMAdapter (official BayesCap_for_CLIP layout: residual trunk + mean /
inv_alpha / beta heads, hidden 256).

Why "stabilized": the official heads end in ReLU, so some output units of inv_alpha / beta die at exactly 0;
the generalized-Gaussian variance of those units explodes to a sample-independent constant and the
aggregated uncertainty is at chance (see official_check/). The only change here:
  inv_alpha = softplus(.) + 1e-3,   beta = 0.1 + softplus(.)   (final ReLU of both heads -> identity)
with the NLL and log-variance of the generalized Gaussian computed in closed form with these floors.
Paper setting (variant stable_nll1_cross1e-4): NLL weight 1, cross-modal weight 1e-4, L1 weight 1,
Adam lr 8e-5 with cosine decay, batch 256, 60k steps on the 512k-pair CC3M subset
(encode_cc3m_embeddings.py), 15 MC-dropout passes (p=0.3) at evaluation.

Evaluation: OpenCLIP cosine top-1 verification AUROC on COCO / Flickr30k / WIT-EN for
  {query, pair} x {aleatoric (mean_d var), log_aleatoric (mean_d log var), epistemic (MC-dropout var of mean)}
(pair = query + selected top-1 candidate). Retrieval is OpenCLIP cosine (adapter means ~= inputs).
Evaluation embeddings come from the shared embedding cache of reproduce/prepare.py
($VMF_CLIP_CACHE_DIR, default outputs/table2_confidence/embedding_cache) and are encoded if missing.

Usage (repo root):
  python baselines/probvlm/train_eval_probvlm_stable.py --seed 0 --steps 60000 --variants stable_nll1_cross1e-4
  python baselines/probvlm/train_eval_probvlm_stable.py --seed 0 --eval-only \
      --adapter $VMF_CLIP_PROB_BASELINES_DIR/probvlm/adapter_stable_nll1_cross1e-4_seed0_steps60000.pt
Outputs ($VMF_CLIP_PROB_BASELINES_DIR/probvlm/): stable_auroc_seed{S}_steps{N}.csv, adapter_<variant>_seed{S}_steps{N}.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_common as E  # noqa: E402
import table1_ablation as ab  # noqa: E402
import table2_confidence_benchmark as bench  # noqa: E402
from norm_analysis import VMF_CLIP_SRC  # noqa: E402
from table2_confidence_core import ProbVLMAdapter, cosine_top1_details  # noqa: E402

DEVICE = E.DEVICE
OUT = E.RESULTS / "probvlm"
CACHE = Path(os.environ.get("VMF_CLIP_CACHE_DIR", E.ROOT / "outputs" / "table2_confidence" / "embedding_cache"))
VARIANTS = {"stable_official_1e-4_1e-4": (1e-4, 1e-4), "stable_nll1e-2_cross1": (1e-2, 1.0),
            "stable_nll1_cross1": (1.0, 1.0), "stable_nll1_cross1e-4": (1.0, 1e-4)}


def make_adapter():
    ad = ProbVLMAdapter(512, 256, 0.1)
    for tower in (ad.image, ad.text):
        tower.inv_alpha_head[3] = nn.Identity()
        tower.beta_head[3] = nn.Identity()
    return ad.to(DEVICE)


def heads(tower, x):
    mu, a, b = tower(x)
    return mu, F.softplus(a) + 1e-3, 0.1 + F.softplus(b)


def gg_nll(mu, inv_alpha, beta, target):
    r = (mu - target).abs()
    return ((r * inv_alpha).clamp_min(1e-12).pow(beta) - inv_alpha.log() - beta.log() + torch.lgamma(1.0 / beta)).mean()


def log_var(inv_alpha, beta):
    return -2.0 * inv_alpha.log() + torch.lgamma(3.0 / beta) - torch.lgamma(1.0 / beta)


def loss_fn(adapter, img, txt, nll_w, cross_w):
    def obj(tower_out, target):
        mu, ia, b = tower_out
        return F.l1_loss(mu, target) + nll_w * gg_nll(mu, ia, b, target)
    io, to = heads(adapter.image, img), heads(adapter.text, txt)
    return obj(io, img) + obj(to, txt) + cross_w * (obj(io, txt) + obj(to, img))


def train(nll_w, cross_w, emb, val, steps, batch, lr, seed):
    torch.manual_seed(seed)
    ad = make_adapter()
    opt = torch.optim.Adam(ad.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    img, txt = emb["image_mu"].to(DEVICE).float(), emb["text_mu"].to(DEVICE).float()
    vi, vt = val["image_mu"].to(DEVICE).float(), val["text_mu"].to(DEVICE).float()
    ad.train()
    for step in range(steps):
        idx = torch.randint(0, img.shape[0], (batch,), device=DEVICE)
        loss = loss_fn(ad, img[idx], txt[idx], nll_w, cross_w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        if (step + 1) % 5000 == 0:
            ad.eval()
            with torch.no_grad():
                vl = loss_fn(ad, vi, vt, nll_w, cross_w)
            ad.train()
            print(f"    step {step + 1}: train {loss.item():.4f} val {vl.item():.4f}", flush=True)
    return ad.eval()


@torch.no_grad()
def uncertainty(tower, x, mc_passes=15, dropout=0.3):
    for m in tower.modules():
        if isinstance(m, nn.Dropout):
            m.p = dropout; m.train()
    means, lv = [], []
    for _ in range(mc_passes):
        mu, ia, b = heads(tower, x)
        means.append(mu); lv.append(log_var(ia, b))
    lv = torch.stack(lv).mean(0)
    return {"log_aleatoric": lv.mean(1).cpu(), "aleatoric": lv.exp().mean(1).cpu(),
            "epistemic": torch.stack(means).var(0, unbiased=False).mean(1).cpu()}


def openclip_payload(seed, label, records, captions):
    """Frozen OpenCLIP eval embeddings from the shared cache (encoded and cached if missing)."""
    ckpt = Path(E.OPENCLIP_CKPT.format(seed=seed))
    args = SimpleNamespace(cache_dir=str(CACHE), max_samples=None, batch_size=256, num_workers=12,
                           text_batch_size=None)
    path = bench.cache_path(CACHE, ckpt, label, None)
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    model, tok, pre, *_ = ab.load_model(source_path=VMF_CLIP_SRC, model_path=ckpt, model_name_cli=None, device=DEVICE)
    payload = bench.load_or_encode(model, tok, pre, records, captions, ckpt, label, args, DEVICE)
    del model
    return payload


def load_evals(seed):
    """OpenCLIP cosine top-1 details on COCO / Flickr30k / WIT-EN."""
    evals = []
    for label, records, captions, _ in E.eval_pools():
        _, i2t, t2i = E.base.build_ground_truth(records)
        p = openclip_payload(seed, label, records, captions)
        im, tm = p["image_mu"].float().to(DEVICE), p["text_mu"].float().to(DEVICE)
        det = {"i2t": cosine_top1_details(im, tm, E.normalize_positives(i2t), p["image_norm"], p["text_norm"]),
               "t2i": cosine_top1_details(tm, im, E.normalize_positives(t2i), p["text_norm"], p["image_norm"])}
        evals.append((label, im, tm, det))
    return evals


def evaluate(ad, name, seed, evals):
    rows = []
    for label, im, tm, det in evals:
        ui, ut = uncertainty(ad.image, im), uncertainty(ad.text, tm)
        for direction, uq, uc in (("i2t", ui, ut), ("t2i", ut, ui)):
            d = det[direction]
            sel = d["top1_index"]
            for comp in ("aleatoric", "log_aleatoric", "epistemic"):
                for scope, unc in (("query", uq[comp]), ("pair", uq[comp] + uc[comp][sel])):
                    rows.append({"variant": name, "seed": seed, "dataset": label, "direction": direction,
                                 "signal": f"{scope}_{comp}", "auroc": E.binary_auroc(-unc.double(), d["correct"])})
    for sig in dict.fromkeys(r["signal"] for r in rows):
        v = {dr: np.mean([r["auroc"] for r in rows if r["signal"] == sig and r["direction"] == dr]) for dr in ("i2t", "t2i")}
        print(f"    {sig:20s} i2t {v['i2t']:.3f}  t2i {v['t2i']:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--eval-only", action="store_true", help="evaluate an existing adapter (--adapter)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--mc-seed", type=int, default=None, help="torch seed for the MC-dropout passes (eval-only)")
    args = ap.parse_args()
    evals = load_evals(args.seed)
    rows = []
    if args.eval_only:
        ck = torch.load(args.adapter, map_location="cpu", weights_only=False)
        ad = make_adapter()
        ad.load_state_dict(ck["adapter"])
        ad.eval()
        if args.mc_seed is not None:
            torch.manual_seed(args.mc_seed)
        name = Path(args.adapter).stem
        print(f"[eval-only] {name}", flush=True)
        rows = evaluate(ad, name, args.seed, evals)
        E.write_csv(OUT / f"evalonly_auroc_{name}.csv", rows)
        return
    emb = torch.load(OUT / f"cc3m_train_emb_seed{args.seed}.pt", weights_only=False)
    val = torch.load(OUT / f"cc3m_validation_emb_seed{args.seed}.pt", weights_only=False)
    for name in args.variants.split(","):
        nll_w, cross_w = VARIANTS[name]
        print(f"[{name}] nll={nll_w} cross={cross_w}", flush=True)
        ad = train(nll_w, cross_w, emb, val, args.steps, args.batch, args.lr, args.seed)
        rows += evaluate(ad, name, args.seed, evals)
        torch.save({"adapter": ad.state_dict(), "stable_heads": True, "nll_weight": nll_w,
                    "cross_modal_weight": cross_w, "steps": args.steps},
                   OUT / f"adapter_{name}_seed{args.seed}_steps{args.steps}.pt")
    E.write_csv(OUT / f"stable_auroc_seed{args.seed}_steps{args.steps}.csv", rows)


if __name__ == "__main__":
    main()
