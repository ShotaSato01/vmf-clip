#!/usr/bin/env python3
"""Shared helpers for the camera-ready analyses computed from the embedding cache.

Used by reproduce/{table2_per_dataset, appendix_a_probes, appendix_b_entropy_interventions,
appendix_h_calibration, appendix_h_error_decomposition}.py. Nothing is re-encoded: every
analysis reads the per-(model, dataset) embedding cache written by reproduce/prepare.py
(image/text directions + pre-normalized norms) and the held-out CC3M reference norms
(results/calibration/cc3m_norms_{openclip,vmf}_seed{N}.json, also from prepare.py).

Conventions (identical to lib/train_calib/recompute_train_calib_from_cache.py):
c0 = 0.3, kappa from the CC3M reference norm of each seed and modality (the paper's
calibration), pair eta at the realized top-1 angle, PPK entropy at scale 1, cosine entropy
at each model's trained logit scale (LOGIT_SCALE below).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("VMF_CLIP_CACHE_DIR", ROOT / "outputs" / "table2_confidence" / "embedding_cache"))
CALIB = ROOT / "results" / "calibration"
OUT = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "train_calib")) / "camera_ready"

os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
for _p in (ROOT / "vMF_CLIP" / "src", ROOT / "lib"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import retrieval_base as base  # noqa: E402
import table1_ablation as ab  # noqa: E402
from norm_analysis import default_split_for_data  # noqa: E402
from table2_confidence_core import _fit_logistic_regression, _stratified_folds, binary_auroc  # noqa: E402,F401
from vmf_clip.loss import ppk_vmf_logits  # noqa: E402

C0, DIM = 0.3, 512
ALPHA = (DIM - 1) / 2.0
SEEDS = (0, 1, 2)
DATASETS = ("coco", "flickr", "wit")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_STEM = {
    "openclip": "openclip_vit_b32_cc3m_baseline_seed{seed}",
    "vmf_clip": "vmf_clip_vit_b32_cc3m_c03_seed{seed}",
}
ANCHOR_STEM = {"openclip": "cc3m_norms_openclip_seed{seed}.json", "vmf_clip": "cc3m_norms_vmf_seed{seed}.json"}
CKPT_TEMPLATE = {
    "openclip": os.environ.get(
        "VMF_CLIP_OPENCLIP_SEED_CKPT",
        str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}" / "checkpoints" / "epoch_30.pt")),
    "vmf_clip": os.environ.get(
        "VMF_CLIP_SEED_CKPT",
        str(ROOT / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}" / "checkpoints" / "epoch_30.pt")),
}
# Trained inverse temperatures gamma = exp(logit_scale) of the released ViT-B/32 checkpoints
# (seed 0/1/2), used ONLY for the cosine softmax (entropy, native top-1 probability). The OpenCLIP
# values are the checkpoints' exp(logit_scale) rounded to 2 decimals (exact: 45.1664 / 45.1039 /
# 44.8915), which is what the paper's numbers were computed with. vMF-CLIP never updates the
# logit scale (its loss is the PPK score), so it stays at the open_clip initialization 1/0.07.
# check_logit_scales() compares these constants against the checkpoints when they are present.
LOGIT_SCALE = {("openclip", 0): 45.17, ("openclip", 1): 45.10, ("openclip", 2): 44.89,
               ("vmf_clip", 0): 14.286, ("vmf_clip", 1): 14.286, ("vmf_clip", 2): 14.286}


def check_logit_scales(tol: float = 0.01) -> None:
    for (encoder, seed), value in LOGIT_SCALE.items():
        path = Path(CKPT_TEMPLATE[encoder].format(seed=seed))
        if not path.exists():
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        sd = ckpt.get("state_dict", ckpt)
        key = next((k for k in sd if k.endswith("logit_scale")), None)
        if key is None:
            continue
        actual = float(sd[key].float().exp().clamp(max=100))
        if abs(actual - value) > tol:
            warnings.warn(f"{path}: exp(logit_scale)={actual:.4f} differs from the paper constant {value}; "
                          "the cosine entropy / top-1 probability numbers will differ slightly")


# ---------------------------------------------------------------- data
def normalize_positives(values):
    out = []
    for v in values:
        if isinstance(v, torch.Tensor):
            out.append([int(i) for i in v.reshape(-1).tolist()])
        elif isinstance(v, (set, list, tuple)):
            out.append(sorted(int(i) for i in v))
        else:
            out.append([int(v)])
    return out


def pad_positives(pos):
    width = max(len(p) for p in pos)
    t = torch.full((len(pos), width), -1, dtype=torch.long)
    for i, p in enumerate(pos):
        t[i, :len(p)] = torch.tensor(p)
    return t.to(DEVICE)


def iter_datasets():
    """Yield (label, {"i2t": padded positives [Q,P], "t2i": ...}) for COCO, Flickr30k, WIT-EN."""
    for data_arg, label in base.resolve_dataset_jobs(",".join(DATASETS)):
        records = base.load_records(data_arg, default_split_for_data(data_arg))
        _, image_to_text, text_to_image = base.build_ground_truth(records)
        yield label, {"i2t": pad_positives(normalize_positives(image_to_text)),
                      "t2i": pad_positives(normalize_positives(text_to_image))}


def load_cache(encoder, seed, label):
    stem = CACHE_STEM[encoder].format(seed=seed)
    hits = [p for p in glob.glob(str(CACHE / f"{stem}_epoch_30_*_{label}_all.pt")) if "mcd" not in p]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one cache file for {stem}/{label} under {CACHE}, got {hits}; "
                                "run reproduce/prepare.py first")
    return torch.load(hits[0], map_location="cpu", weights_only=False)


def train_ref(encoder, seed):
    path = CALIB / ANCHOR_STEM[encoder].format(seed=seed)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run reproduce/prepare.py first")
    j = json.loads(path.read_text())
    return j["cc3m_mean_img_norm"], j["cc3m_mean_txt_norm"]


def towers(encoder, seed, label):
    """{"image": (mu, norm, kappa), "text": (...)} on DEVICE under the CC3M calibration."""
    p = load_cache(encoder, seed, label)
    ir, tr = train_ref(encoder, seed)
    out = {}
    for side, ref in (("image", ir), ("text", tr)):
        mu = p[f"{side}_mu"].float().to(DEVICE)
        n = p[f"{side}_norm"].float().to(DEVICE)
        out[side] = (mu, n, ab.norm_to_kappa(n, ref, c0=C0, d=DIM))
    return out


DIRECTIONS = (("i2t", "image", "text"), ("t2i", "text", "image"))


# ---------------------------------------------------------------- scores
def score_matrix(q_mu, c_mu, kq, kc, rule, q_is_image):
    """Rows = queries. PPK is symmetric in its arguments up to transpose."""
    if rule == "cosine":
        return q_mu @ c_mu.T
    if q_is_image:
        return ppk_vmf_logits(q_mu, c_mu, kq, kc)
    return ppk_vmf_logits(c_mu, q_mu, kc, kq).T


def details(scores, pos_pad, entropy_scale):
    """Rank of the best positive, top-1 index, top-1/top-2 margin and softmax entropy per query."""
    best = scores.gather(1, pos_pad.clamp(min=0)).masked_fill(pos_pad < 0, -float("inf")).max(1).values
    rank = (scores > best[:, None]).sum(1) + 1
    top2 = scores.topk(2, dim=1)
    logits = scores * entropy_scale
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    H = -(logp.exp() * logp).sum(1)
    return {"rank": rank.cpu(), "top1": top2.indices[:, 0].cpu(),
            "margin": (top2.values[:, 0] - top2.values[:, 1]).cpu(), "H": H.cpu()}


def eta(kq, kc, cos):
    """Pair sensitivity (Eq. 8) at the realized angle."""
    rho2 = (kq ** 2 + kc ** 2 + 2 * kq * kc * cos).clamp_min(1e-6)
    return kq * kc / (ALPHA + torch.sqrt(ALPHA ** 2 + rho2))


def probe_oof(features, correct, folds=5, seed=12345):
    """5-fold out-of-fold logistic probe AUROC (stratified folds, standardized features)."""
    labels = correct.bool().cpu()
    x = torch.stack([f.double().cpu() for f in features], 1)
    fid = _stratified_folds(labels, folds, seed)
    pred = torch.empty(labels.numel(), dtype=torch.float64)
    for k in range(folds):
        tr, te = fid != k, fid == k
        m, s = x[tr].mean(0), x[tr].std(0, unbiased=False).clamp_min(1e-12)
        w = _fit_logistic_regression((x[tr] - m) / s, labels[tr], weight_decay=1e-3, max_iter=100)
        xt = torch.cat(((x[te] - m) / s, torch.ones(int(te.sum()), 1, dtype=x.dtype)), 1)
        pred[te] = torch.sigmoid(xt @ w)
    return binary_auroc(pred.float(), labels)


# ---------------------------------------------------------------- io
def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}", flush=True)


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def need_compute(paths, force: bool) -> bool:
    if force or not all(Path(p).exists() for p in paths):
        return True
    print("[skip] outputs exist (pass --force to recompute): " + ", ".join(str(p) for p in paths))
    return False
