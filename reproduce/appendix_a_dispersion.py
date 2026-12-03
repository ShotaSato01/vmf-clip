#!/usr/bin/env python3
"""Appendix A "Concentration and Realized Dispersion" (Table Ap. dispersion) and the main
paper's Modality-Wise statement "text concentration tracks caption agreement (Spearman
0.22-0.28 on COCO and Flickr30k)".

Correlates each side's norm-derived concentration (c0 = 0.3, held-out CC3M reference norms;
Spearman rho is invariant to the monotone norm->kappa map, so the OpenCLIP columns equal its
raw-norm correlations) with dispersion proxies, three seeds per encoder:

  stage "stats" (embedding cache only)
    text_loo     co-caption agreement: cos(caption, mean of the other captions of its image)
    text_knn     kNN concentration: resultant length of the 10 nearest same-modality neighbours
    image_capR   caption-group spread: bias-corrected resultant length of the image's captions
    + controls (shuffled kappa, partial on caption length, cross-modal fit, kappa_hat of the
      caption set) and the caption-group resultant-length medians (Table row "median").
  stage "ci" (CPU): image-level bootstrap (1,000 resamples, captions kept with their image)
    of text_loo / text_group_kappahat / image_capR per seed, and of the OpenCLIP - vMF-CLIP
    difference (seed-paired).
  stage "aug" (GPU, re-encodes COCO + Flickr30k images): augmentation stability = resultant
    length of 10 light augmentations (RandomResizedCrop 0.6-1, flip, ColorJitter 0.2) of each
    image, vs. the clean image's kappa. Augmentations are seeded (the paper's run was not),
    so this row reproduces to about +-0.01.

Inputs: embedding cache + results/calibration/ anchors (reproduce/prepare.py); for "aug" the
epoch-30 checkpoints (VMF_CLIP_SEED_CKPT / VMF_CLIP_OPENCLIP_SEED_CKPT) and the image data.
Outputs: outputs/train_calib/camera_ready/dispersion_{per_seed,summary,scale,bootstrap,
augmentation}.csv. Each stage is skipped when its CSV exists (--force recomputes).

Usage (repo root): python reproduce/appendix_a_dispersion.py [--force] [--skip-aug]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402

KNN = 10
N_BOOT = 1000
K_AUG = 10
ENCODERS = ("openclip", "vmf_clip")
PER_SEED = cr.OUT / "dispersion_per_seed.csv"
SUMMARY = cr.OUT / "dispersion_summary.csv"
SCALE = cr.OUT / "dispersion_scale.csv"
BOOT = cr.OUT / "dispersion_bootstrap.csv"
AUG = cr.OUT / "dispersion_augmentation.csv"


# ---------------------------------------------------------------- statistics helpers
def rankdata(a):
    a = np.asarray(a, dtype=np.float64)
    order = a.argsort(kind="mergesort")
    ranks = np.empty(len(a))
    ranks[order] = np.arange(1, len(a) + 1)
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)  # average ties
    return (np.bincount(inv, weights=ranks) / cnt)[inv]


def sp(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def partial_spearman(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))

    def resid(a):
        A = np.stack([rz, np.ones_like(rz)], 1)
        return a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def banerjee(r):
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return r * (cr.DIM - r ** 2) / (1 - r ** 2)


def unbiased_resultant(mu_group):
    """Population mean resultant length from n unit vectors: E||sum||^2 = n + n(n-1) rho^2."""
    n = mu_group.shape[0]
    r2 = float((mu_group.sum(0) ** 2).sum()) / n ** 2
    return float(np.sqrt(max((n * r2 - 1.0) / (n - 1.0), 0.0)))


@torch.no_grad()
def knn_resultant(mu, k=KNN, chunk=2048):
    mu = mu.to(cr.DEVICE)
    out = []
    for s in range(0, mu.shape[0], chunk):
        sim = mu[s:s + chunk] @ mu.T
        idx = torch.arange(s, min(s + chunk, mu.shape[0]), device=cr.DEVICE)
        sim[torch.arange(len(idx)), idx] = -2.0
        nb = sim.topk(k, dim=1).indices
        out.append(mu[nb].mean(1).norm(dim=1).cpu())
    return torch.cat(out).numpy()


def kappas(encoder, seed, p):
    ir, tr = cr.train_ref(encoder, seed)
    k_img = cr.ab.norm_to_kappa(p["image_norm"].float(), ir, c0=cr.C0, d=cr.DIM).numpy().astype(np.float64)
    k_txt = cr.ab.norm_to_kappa(p["text_norm"].float(), tr, c0=cr.C0, d=cr.DIM).numpy().astype(np.float64)
    return k_img, k_txt


def caption_groups(label_filter):
    for data_arg, label in cr.base.resolve_dataset_jobs(label_filter):
        records = cr.base.load_records(data_arg, cr.default_split_for_data(data_arg))
        captions, image_to_text, _ = cr.base.build_ground_truth(records)
        groups = [sorted(int(t) for t in s) for s in image_to_text]
        multi = [i for i, g in enumerate(groups) if len(g) >= 2]
        yield label, records, captions, groups, multi


# ---------------------------------------------------------------- stage "stats"
def stage_stats():
    rows, scale_rows = [], []
    rng = np.random.default_rng(12345)
    for label, _, captions, groups, multi in caption_groups("coco,flickr,wit"):
        words = np.array([len(str(c).split()) for c in captions], dtype=np.float64)
        print(f"[{label}] images={len(groups)} texts={len(captions)} multi-caption images={len(multi)}", flush=True)
        for encoder in ENCODERS:
            for seed in cr.SEEDS:
                p = cr.load_cache(encoder, seed, label)
                img_mu, txt_mu = p["image_mu"].float(), p["text_mu"].float()
                k_img, k_txt = kappas(encoder, seed, p)
                I, T = img_mu.numpy().astype(np.float64), txt_mu.numpy().astype(np.float64)

                loo_t, loo_v = [], []
                for i in multi:
                    g = groups[i]
                    S = T[g].sum(0)
                    for t in g:
                        m = S - T[t]
                        loo_t.append(t)
                        loo_v.append(float(T[t] @ m / np.linalg.norm(m)))
                loo_t, loo_v = np.array(loo_t), np.array(loo_v)
                cap_img = np.empty(len(captions), dtype=int)
                for i, g in enumerate(groups):
                    cap_img[g] = i
                xmod_t = (T * I[cap_img]).sum(1)

                grp_R = np.array([unbiased_resultant(T[groups[i]]) for i in multi])
                grp_kt = np.array([k_txt[groups[i]].mean() for i in multi])
                grp_ki = k_img[multi]
                img_xmod = np.array([float((T[groups[i]] @ I[i]).mean()) for i in range(len(groups))])
                knn_t = knn_resultant(txt_mu)
                knn_i = knn_resultant(img_mu)

                stats = {
                    "text_loo": sp(k_txt[loo_t], loo_v),
                    "text_loo_partial_words": partial_spearman(k_txt[loo_t], loo_v, words[loo_t]),
                    "text_loo_shuffled": sp(rng.permutation(k_txt)[loo_t], loo_v),
                    "text_group_kappahat": sp(grp_kt, banerjee(grp_R)),
                    "text_xmodal": sp(k_txt, xmod_t),
                    "text_xmodal_partial_words": partial_spearman(k_txt, xmod_t, words),
                    "text_knn": sp(k_txt, knn_t),
                    "text_words": sp(k_txt, words),
                    "image_capR": sp(grp_ki, grp_R),
                    "image_capR_shuffled": sp(rng.permutation(grp_ki), grp_R),
                    "image_xmodal": sp(k_img, img_xmod),
                    "image_knn": sp(k_img, knn_i),
                }
                for name, val in stats.items():
                    rows.append({"dataset": label, "encoder": encoder, "seed": seed, "stat": name, "spearman": val})
                scale_rows.append({
                    "dataset": label, "encoder": encoder, "seed": seed,
                    "kappa_txt_median": float(np.median(k_txt)), "kappa_img_median": float(np.median(k_img)),
                    "kappahat_capset_median": float(np.median(banerjee(grp_R))),
                    "capset_R_median": float(np.median(grp_R)),
                })
                print(f"  {encoder} s{seed}: " + " ".join(f"{k}={v:+.3f}" for k, v in stats.items()), flush=True)

    agg = defaultdict(list)
    for r in rows:
        agg[(r["stat"], r["dataset"], r["encoder"])].append(r["spearman"])
    summary = [{"stat": s, "dataset": d, "encoder": e, "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))}
               for (s, d, e), v in agg.items()]
    cr.write_csv(PER_SEED, rows)
    cr.write_csv(SCALE, scale_rows)
    cr.write_csv(SUMMARY, summary)


# ---------------------------------------------------------------- stage "ci"
def stage_ci():
    names = ("text_loo", "text_group_kappahat", "image_capR")
    rows = []
    rng = np.random.default_rng(0)
    for label, _, _, groups, multi in caption_groups("coco,flickr"):
        boots = rng.integers(0, len(multi), size=(N_BOOT, len(multi)))
        per = {}
        for encoder in ENCODERS:
            for seed in cr.SEEDS:
                p = cr.load_cache(encoder, seed, label)
                k_img, k_txt = kappas(encoder, seed, p)
                T = p["text_mu"].numpy().astype(float)
                loo_k, loo_v, grp_R, grp_kt = [], [], [], []
                for i in multi:
                    g = groups[i]
                    S = T[g].sum(0)
                    loo_k.append(k_txt[g])
                    loo_v.append(np.array([float(T[t] @ (S - T[t]) / np.linalg.norm(S - T[t])) for t in g]))
                    grp_R.append(unbiased_resultant(T[g]))
                    grp_kt.append(k_txt[g].mean())
                R, kt, ki = np.array(grp_R), np.array(grp_kt), k_img[multi]

                def stats(sel):
                    lk = np.concatenate([loo_k[j] for j in sel])
                    lv = np.concatenate([loo_v[j] for j in sel])
                    return np.array([sp(lk, lv), sp(kt[sel], banerjee(R[sel])), sp(ki[sel], R[sel])])

                point = stats(np.arange(len(multi)))
                bs = np.stack([stats(b) for b in boots])
                per[(encoder, seed)] = bs
                for j, name in enumerate(names):
                    rows.append({"dataset": label, "encoder": encoder, "seed": seed, "stat": name, "point": point[j],
                                 "ci_lo": float(np.quantile(bs[:, j], .025)),
                                 "ci_hi": float(np.quantile(bs[:, j], .975))})
                print(f"  [{label}] bootstrap {encoder} s{seed} done", flush=True)
        for seed in cr.SEEDS:
            diff = per[("openclip", seed)] - per[("vmf_clip", seed)]
            for j, name in enumerate(names):
                rows.append({"dataset": label, "encoder": "openclip-vmf_clip", "seed": seed, "stat": name,
                             "point": float(np.median(diff[:, j])),
                             "ci_lo": float(np.quantile(diff[:, j], .025)),
                             "ci_hi": float(np.quantile(diff[:, j], .975))})
    cr.write_csv(BOOT, rows)


# ---------------------------------------------------------------- stage "aug"
def stage_aug():
    import torchvision.transforms as Tv
    from torch.utils.data import DataLoader, Dataset

    class AugSet(Dataset):
        def __init__(self, records, preprocess):
            self.records, self.pre = records, preprocess
            norm = [t for t in preprocess.transforms if isinstance(t, Tv.Normalize)][0]
            self.aug = Tv.Compose([
                Tv.RandomResizedCrop(224, scale=(0.6, 1.0), interpolation=Tv.InterpolationMode.BICUBIC),
                Tv.RandomHorizontalFlip(), Tv.ColorJitter(0.2, 0.2, 0.2), Tv.ToTensor(), norm])

        def __len__(self):
            return len(self.records)

        def __getitem__(self, i):
            img = cr.ab.ensure_pil_rgb(cr.ab.extract_image_like(self.records[i]))
            return self.pre(img), torch.stack([self.aug(img) for _ in range(K_AUG)])

    assert cr.DEVICE.type == "cuda", "stage 'aug' needs a GPU"
    rows = []
    for label, records, _, _, _ in caption_groups("coco,flickr"):
        for encoder in ENCODERS:
            for seed in cr.SEEDS:
                ckpt = cr.CKPT_TEMPLATE[encoder].format(seed=seed)
                model, _, pre, _, _, _ = cr.ab.load_model(source_path=cr.ROOT / "vMF_CLIP" / "src",
                                                          model_path=cr.ab.resolve_checkpoint_path(ckpt),
                                                          model_name_cli=None, device=cr.DEVICE)
                model.eval()
                ir, _ = cr.train_ref(encoder, seed)
                norms, R, cos_clean = [], [], []
                torch.manual_seed(seed)  # seeds the DataLoader workers' augmentation RNG
                with torch.no_grad():
                    for clean, augs in DataLoader(AugSet(records, pre), batch_size=64, num_workers=12):
                        with torch.autocast("cuda", dtype=torch.float16):
                            z = model.encode_image(clean.to(cr.DEVICE), normalize=False).float()
                            za = model.encode_image(augs.flatten(0, 1).to(cr.DEVICE), normalize=False).float()
                        mu = torch.nn.functional.normalize(z, dim=-1)
                        mua = torch.nn.functional.normalize(za, dim=-1).view(z.shape[0], K_AUG, -1)
                        norms.append(z.norm(dim=-1).cpu())
                        R.append(mua.mean(1).norm(dim=-1).cpu())
                        cos_clean.append((mua * mu[:, None]).sum(-1).mean(1).cpu())
                k = cr.ab.norm_to_kappa(torch.cat(norms), ir, c0=cr.C0, d=cr.DIM).numpy()
                R, cc = torch.cat(R).numpy(), torch.cat(cos_clean).numpy()
                rows.append({"dataset": label, "encoder": encoder, "seed": seed,
                             "spearman_kappa_augR": sp(k, R), "spearman_kappa_augcos": sp(k, cc),
                             "augR_median": float(np.median(R))})
                print(f"  [{label}] {encoder} s{seed}: rho(kappa, augR)={rows[-1]['spearman_kappa_augR']:+.3f}",
                      flush=True)
                del model
                torch.cuda.empty_cache()
    cr.write_csv(AUG, rows)


# ---------------------------------------------------------------- report
def report():
    summ = {(r["stat"], r["dataset"], r["encoder"]): float(r["mean"]) for r in cr.read_csv(SUMMARY)}
    scale = defaultdict(list)
    for r in cr.read_csv(SCALE):
        scale[(r["dataset"], r["encoder"])].append(float(r["capset_R_median"]))
    aug = defaultdict(list)
    if AUG.exists():
        for r in cr.read_csv(AUG):
            aug[(r["dataset"], r["encoder"])].append(float(r["spearman_kappa_augR"]))
    cols = [(d, e) for d in ("coco", "flickr") for e in ENCODERS]

    def line(name, values):
        print(f"{name:42s}" + "".join(f"{v:>11.3f}" if v is not None else f"{'n/a':>11s}" for v in values))

    print("\n=== Table Ap. dispersion: Spearman rho with kappa (or norm), mean over 3 seeds ===")
    print(f"{'':42s}" + "".join(f"{d[:6] + '/' + ('OC' if e == 'openclip' else 'vMF'):>11s}" for d, e in cols))
    line("text: co-caption agreement", [summ[("text_loo", d, e)] for d, e in cols])
    line("text: kNN concentration", [summ[("text_knn", d, e)] for d, e in cols])
    line("image: augmentation stability", [np.mean(aug[(d, e)]) if aug[(d, e)] else None for d, e in cols])
    line("image: caption-group resultant length", [summ[("image_capR", d, e)] for d, e in cols])
    line("caption-group resultant length (median)", [np.mean(scale[(d, e)]) for d, e in cols])

    if BOOT.exists():
        boot = cr.read_csv(BOOT)
        print("\n=== bootstrap (1,000 image resamples), per seed ===")
        for d in ("coco", "flickr"):
            pts = [float(r["point"]) for r in boot
                   if r["dataset"] == d and r["encoder"] == "vmf_clip" and r["stat"] == "text_loo"]
            lo_all = all(float(r["ci_lo"]) > 0 for r in boot
                         if r["dataset"] == d and r["encoder"] in ENCODERS and r["stat"] in ("text_loo", "text_group_kappahat"))
            diff_sig = all(float(r["ci_lo"]) > 0 for r in boot
                           if r["dataset"] == d and r["encoder"] == "openclip-vmf_clip" and r["stat"] != "image_capR")
            print(f"  {d:6s} vMF-CLIP co-caption agreement per seed: {min(pts):.2f}-{max(pts):.2f}; "
                  f"all text-side CIs exclude 0: {lo_all}; OpenCLIP-vMF difference CI > 0 in every seed: {diff_sig}")
    print("\nMain paper (Modality-Wise): text concentration vs caption agreement, vMF-CLIP Spearman "
          f"{summ[('text_loo', 'coco', 'vmf_clip')]:.2f} (COCO) - {summ[('text_loo', 'flickr', 'vmf_clip')]:.2f} (Flickr30k)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute every stage")
    ap.add_argument("--skip-aug", action="store_true", help="skip the GPU augmentation-stability stage")
    args = ap.parse_args()
    if cr.need_compute([PER_SEED, SUMMARY, SCALE], args.force):
        stage_stats()
    if cr.need_compute([BOOT], args.force):
        stage_ci()
    if not args.skip_aug and cr.need_compute([AUG], args.force):
        stage_aug()
    report()


if __name__ == "__main__":
    main()
