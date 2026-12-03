#!/usr/bin/env python3
"""Train-beta recompute for Fig. 3 (chain) and Tables 3/4 (camera-ready numbering) from the embedding cache.

Recomputes every calibration-dependent paper quantity from the shared embedding cache
(written by lib/table2_confidence_benchmark{_angle}.py) under TWO calibration
sources:

  train : reference norm = CC3M-validation mean pre-normalized norm
          (per seed & modality; frozen encoders; anchors from
          results/calibration/cc3m_norms_{vmf,openclip}_seed{N}.json, produced
          by lib/train_calib/cc3m_reference_norms.py).
          THIS IS THE PAPER'S REPORTED CONVENTION.
  eval  : reference norm = evaluation-set mean pre-normalized norm
          (per dataset & modality; the calibration-robustness comparison:
          the paper states all quantities move by at most 0.015 AUROC).

Signal conventions mirror lib/table2_confidence_benchmark_angle.py
(pair_eta at the realized top-1 angle, shuffle seeds 12345/67890).

Outputs (default outputs/train_calib/): train_calib_confidence_per_seed.csv,
train_calib_retrieval_per_seed.csv, train_calib_chain_per_seed.csv.

Usage (repo root): python lib/train_calib/recompute_train_calib_from_cache.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "lib"
SRC = ROOT / "vMF_CLIP" / "src"
CACHE = Path(os.environ.get("VMF_CLIP_CACHE_DIR", ROOT / "outputs" / "table2_confidence" / "embedding_cache"))
CALIB = ROOT / "results" / "calibration"
OUT = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "train_calib"))

os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(SRC))

import retrieval_base as base  # noqa: E402
import table1_ablation as ab  # noqa: E402
import rfunc  # noqa: E402
from norm_analysis import default_split_for_data  # noqa: E402
from table2_confidence_core import (  # noqa: E402
    binary_auroc,
    cosine_top1_details,
    pair_phi,
    retrieval_metrics,
    score_top1_details,
)
from vmf_clip.loss import ppk_vmf_logits  # noqa: E402

C0 = 0.3
DIM = 512
CHUNK = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = "coco,flickr,wit"
SEEDS = (0, 1, 2)
CACHE_STEM = {
    "openclip": "openclip_vit_b32_cc3m_baseline_seed{seed}",
    "vmf_clip": "vmf_clip_vit_b32_cc3m_c03_seed{seed}",
}
ANCHOR_STEM = {"openclip": "cc3m_norms_openclip_seed{seed}.json", "vmf_clip": "cc3m_norms_vmf_seed{seed}.json"}


# ---- mirrors of table2_confidence_benchmark_angle.py helpers ----
def shuffle_control(values, seed=12345):
    v = torch.as_tensor(values).detach().float().cpu()
    g = torch.Generator().manual_seed(seed)
    return v[torch.randperm(v.numel(), generator=g)]


def pair_rho(query_kappa, candidate_kappa, top1_cosine):
    kq = query_kappa.detach().double().cpu()
    kc = candidate_kappa.detach().double().cpu()
    cos = torch.as_tensor(top1_cosine, dtype=torch.float64).detach().cpu().reshape(-1)
    rho = torch.sqrt(torch.clamp(kq ** 2 + kc ** 2 + 2.0 * kq * kc * cos, min=1e-6))
    return kq, kc, rho


def pair_eta_approx(query_kappa, candidate_kappa, top1_cosine, dim=DIM):
    kq, kc, rho = pair_rho(query_kappa, candidate_kappa, top1_cosine)
    alpha = (float(dim) - 1.0) / 2.0
    return (kq * kc) / (alpha + torch.sqrt(alpha ** 2 + rho ** 2))


def shuf_both_pair_eta_approx(query_kappa, candidate_kappa, top1_cosine, dim=DIM):
    kq_s = shuffle_control(query_kappa, seed=12345)
    kc_s = shuffle_control(candidate_kappa, seed=67890)
    return pair_eta_approx(kq_s, kc_s, top1_cosine, dim)


def normalize_positives(values):
    output = []
    for value in values:
        if isinstance(value, torch.Tensor):
            output.append([int(item) for item in value.reshape(-1).tolist()])
        elif isinstance(value, (set, list, tuple)):
            output.append(sorted(int(item) for item in value))
        else:
            output.append([int(value)])
    return output


def load_cache(encoder: str, seed: int, label: str) -> dict[str, torch.Tensor]:
    stem = CACHE_STEM[encoder].format(seed=seed)
    hits = [p for p in glob.glob(str(CACHE / f"{stem}_epoch_30_*_{label}_all.pt")) if "mcd" not in p]
    assert len(hits) == 1, (encoder, seed, label, hits)
    return torch.load(hits[0], map_location="cpu", weights_only=False)


def load_train_refs() -> dict[str, dict[int, tuple[float, float]]]:
    refs: dict[str, dict[int, tuple[float, float]]] = {"vmf_clip": {}, "openclip": {}}
    for encoder, stem in ANCHOR_STEM.items():
        for seed in SEEDS:
            anchor = CALIB / stem.format(seed=seed)
            if anchor.exists():
                j = json.loads(anchor.read_text())
                refs[encoder][seed] = (j["cc3m_mean_img_norm"], j["cc3m_mean_txt_norm"])
    return refs


def ppk_details(image_mu, text_mu, image_kappa, text_kappa, positives, image_norm, text_norm, direction):
    image_kappa = image_kappa.to(image_mu.device)
    text_kappa = text_kappa.to(text_mu.device)
    if direction == "i2t":
        return score_top1_details(
            lambda s, e: ppk_vmf_logits(image_mu[s:e], text_mu, image_kappa[s:e], text_kappa),
            query_count=image_mu.shape[0], candidate_count=text_mu.shape[0],
            positives=positives, query_norm=image_norm, candidate_norm=text_norm, chunk_size=CHUNK)
    return score_top1_details(
        lambda s, e: ppk_vmf_logits(image_mu, text_mu[s:e], image_kappa, text_kappa[s:e]).T,
        query_count=text_mu.shape[0], candidate_count=image_mu.shape[0],
        positives=positives, query_norm=text_norm, candidate_norm=image_norm, chunk_size=CHUNK)


@torch.no_grad()
def chain_quantities(image_mu, image_kappa, q_mu, q_kappa, q_norm):
    """COCO t2i chain over the 5000-image gallery (first caption per image as query)."""
    n = image_mu.shape[0]
    ki = image_kappa.to(DEVICE)
    kq = q_kappa.to(DEVICE)
    ppk = ppk_vmf_logits(image_mu, q_mu, ki, kq).T          # [query, gallery]
    cos = q_mu @ image_mu.T
    probs = torch.softmax(ppk, 1)
    H = -(probs * probs.clamp_min(1e-12).log()).sum(1).cpu()
    correct = torch.arange(n, device=ppk.device)
    rank = (ppk.argsort(1, descending=True) == correct[:, None]).float().argmax(1).cpu()
    hit10 = (rank < 10).float()
    alpha = (DIM - 1) / 2.0
    kq_c, ki_r = kq[:, None], ki[None, :]
    rho2 = kq_c ** 2 + ki_r ** 2 + 2 * kq_c * ki_r * cos
    eta = (kq_c * ki_r) / (alpha + torch.sqrt(alpha ** 2 + rho2))
    eta_bar = eta.mean(1).cpu()
    return {"eta_bar": eta_bar, "H": H, "hit10": hit10, "rank": rank, "q_norm": q_norm}


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.corrcoef(a, b)[0, 1])


def main():
    train_refs = load_train_refs()
    assert train_refs["vmf_clip"] and train_refs["openclip"], (
        f"no CC3M anchors under {CALIB}; run lib/train_calib/cc3m_reference_norms.py first")
    conf_rows, retr_rows, chain_rows = [], [], []
    chain_curves: dict[str, list] = {}

    for data_arg, label in base.resolve_dataset_jobs(DATASETS):
        split = default_split_for_data(data_arg)
        records = base.load_records(data_arg, split)
        captions, image_to_text, text_to_image = base.build_ground_truth(records)
        positives = {"i2t": normalize_positives(image_to_text), "t2i": normalize_positives(text_to_image)}
        first_caption = [min(s) for s in image_to_text]
        print(f"[{label}] images={len(records)} texts={len(captions)}", flush=True)

        for encoder in ("openclip", "vmf_clip"):
            for seed in SEEDS:
                payload = load_cache(encoder, seed, label)
                img_mu = payload["image_mu"].float().to(DEVICE)
                txt_mu = payload["text_mu"].float().to(DEVICE)
                img_n, txt_n = payload["image_norm"].float(), payload["text_norm"].float()

                cosine = {
                    "i2t": cosine_top1_details(img_mu, txt_mu, positives["i2t"], img_n, txt_n, chunk_size=CHUNK),
                    "t2i": cosine_top1_details(txt_mu, img_mu, positives["t2i"], txt_n, img_n, chunk_size=CHUNK),
                }

                betas = {"eval": (float(img_n.mean()), float(txt_n.mean()))}
                if seed in train_refs[encoder]:
                    betas["train"] = train_refs[encoder][seed]

                for calib_source, (img_ref, txt_ref) in betas.items():
                    k_img = ab.norm_to_kappa(img_n, img_ref, c0=C0, d=DIM)
                    k_txt = ab.norm_to_kappa(txt_n, txt_ref, c0=C0, d=DIM)
                    kappas = {"image": k_img, "text": k_txt}

                    for direction, q_tower, c_tower in (("i2t", "image", "text"), ("t2i", "text", "image")):
                        det = cosine[direction]
                        kq = kappas[q_tower]
                        kc = kappas[c_tower][det["top1_index"]]
                        sig = {
                            "cosine_margin": det["cosine_margin"],
                            "pair_phi": pair_phi(kq, kc, rfunc.R),
                            "pair_eta_angle": pair_eta_approx(kq, kc, det["top1_cosine"]),
                            "shuf_both_pair_eta": shuf_both_pair_eta_approx(kq, kc, det["top1_cosine"]),
                            "query_kappa": kq,
                            "cand_kappa": kc,
                        }
                        for name, values in sig.items():
                            conf_rows.append({
                                "dataset": label, "direction": direction, "encoder": encoder,
                                "seed": seed, "retriever": "cosine", "calib_source": calib_source,
                                "signal": name, "AUROC": binary_auroc(torch.as_tensor(values), det["correct"]),
                                "top1_accuracy": float(det["correct"].float().mean()),
                            })

                    if encoder == "vmf_clip":
                        for direction, q_tower, c_tower in (("i2t", "image", "text"), ("t2i", "text", "image")):
                            det = ppk_details(img_mu, txt_mu, k_img, k_txt, positives[direction], img_n, txt_n, direction)
                            row = {"dataset": label, "direction": direction, "encoder": encoder,
                                   "seed": seed, "retriever": "ppk", "calib_source": calib_source}
                            retr_rows.append({**row, **retrieval_metrics(det["rank"])})
                            kq = kappas[q_tower]
                            kc = kappas[c_tower][det["top1_index"]]
                            q_mu_d = img_mu if direction == "i2t" else txt_mu
                            c_mu_d = txt_mu if direction == "i2t" else img_mu
                            sel_cos = (q_mu_d.float().cpu() * c_mu_d.float().cpu()[det["top1_index"]]).sum(1)
                            sig = {
                                "ppk_margin": det["score_margin"],
                                "negative_softmax_entropy": det["negative_softmax_entropy"],
                                "pair_phi": pair_phi(kq, kc, rfunc.R),
                                "pair_eta_angle": pair_eta_approx(kq, kc, sel_cos),
                                "shuf_both_pair_eta": shuf_both_pair_eta_approx(kq, kc, sel_cos),
                                "query_kappa": kq,
                                "cand_kappa": kc,
                            }
                            for name, values in sig.items():
                                conf_rows.append({
                                    **row, "signal": name,
                                    "AUROC": binary_auroc(torch.as_tensor(values), det["correct"]),
                                    "top1_accuracy": float(det["correct"].float().mean()),
                                })

                    # ---- chain (Fig. 3): COCO, vMF, t2i, first caption per image ----
                    if encoder == "vmf_clip" and label == "coco":
                        q_idx = torch.tensor(first_caption, dtype=torch.long)
                        ch = chain_quantities(img_mu, k_img, txt_mu[q_idx.to(DEVICE)], k_txt[q_idx], txt_n[q_idx])
                        r = pearson(ch["eta_bar"], ch["H"])
                        chain_rows.append({
                            "seed": seed, "calib_source": calib_source,
                            "pearson_etabar_H": r,
                            "R@10": float(ch["hit10"].mean()),
                        })
                        chain_curves.setdefault(calib_source, []).append(ch)
                        print(f"  chain seed{seed} [{calib_source}] pearson(eta_bar,H)={r:.4f} R@10={float(ch['hit10'].mean()):.4f}", flush=True)

                del img_mu, txt_mu
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
                print(f"  done {encoder} seed{seed} [{label}]", flush=True)

    # ---- binned R@10 vs H (chain figure panel 3 convention: 8 pooled-quantile bins) ----
    for calib_source, chains in chain_curves.items():
        pooled_H = np.concatenate([c["H"].numpy() for c in chains])
        edges = np.quantile(pooled_H, np.linspace(0, 1, 9))
        per_seed_curves = []
        for c in chains:
            H, hit = c["H"].numpy(), c["hit10"].numpy()
            ys = [hit[(H >= edges[i]) & (H <= edges[i + 1] if i == 7 else H < edges[i + 1])].mean() for i in range(8)]
            per_seed_curves.append(ys)
        curve = np.nanmean(np.asarray(per_seed_curves), 0)
        chain_rows.append({
            "seed": "mean", "calib_source": calib_source,
            "pearson_etabar_H": float(np.mean([r["pearson_etabar_H"] for r in chain_rows if r["calib_source"] == calib_source and r["seed"] != "mean"])),
            "R@10": float(np.mean([r["R@10"] for r in chain_rows if r["calib_source"] == calib_source and r["seed"] != "mean"])),
            "binned_R10_max": float(np.nanmax(curve)), "binned_R10_min": float(np.nanmin(curve)),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train_calib_confidence_per_seed.csv", conf_rows),
                       ("train_calib_retrieval_per_seed.csv", retr_rows),
                       ("train_calib_chain_per_seed.csv", chain_rows)):
        keys = sorted({k for r in rows for k in r})
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {OUT / name} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
