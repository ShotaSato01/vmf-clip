#!/usr/bin/env python3
"""Train-beta versions of the two Table 1 rows not covered by
recompute_train_calib_from_cache.py: post-hoc OpenCLIP+PPK and vMF-CLIP
PPK with shuffled kappas. Constant-kappa PPK ranks identically to cosine,
so that row is beta-independent; the cosine rows never touch beta.

Conventions: shuffle seeds 0 (image) / 1 (text) via table1_ablation.make_shuffled.
Computes both beta sources (train = CC3M, the paper's reported convention;
eval = per-dataset mean norm, the robustness comparison).

Writes table1_extras_per_seed.csv (default outputs/train_calib/) and prints the
Table-1-style 3-dataset mean +/- seed sd for R@10.

Usage (repo root): python lib/train_calib/table1_train_calib_extras.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics as st
import sys
from pathlib import Path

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
from norm_analysis import default_split_for_data  # noqa: E402
from table2_confidence_core import retrieval_metrics, score_top1_details  # noqa: E402
from vmf_clip.loss import ppk_vmf_logits  # noqa: E402

C0 = 0.3
DIM = 512
CHUNK = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (0, 1, 2)
CACHE_STEM = {
    "openclip": "openclip_vit_b32_cc3m_baseline_seed{seed}",
    "vmf_clip": "vmf_clip_vit_b32_cc3m_c03_seed{seed}",
}
ANCHOR_STEM = {"openclip": "cc3m_norms_openclip_seed{seed}.json", "vmf_clip": "cc3m_norms_vmf_seed{seed}.json"}


def normalize_positives(values):
    out = []
    for v in values:
        if isinstance(v, torch.Tensor):
            out.append([int(x) for x in v.reshape(-1).tolist()])
        elif isinstance(v, (set, list, tuple)):
            out.append(sorted(int(x) for x in v))
        else:
            out.append([int(v)])
    return out


def load_cache(encoder, seed, label):
    stem = CACHE_STEM[encoder].format(seed=seed)
    hits = [p for p in glob.glob(str(CACHE / f"{stem}_epoch_30_*_{label}_all.pt")) if "mcd" not in p]
    assert len(hits) == 1, (encoder, seed, label, hits)
    return torch.load(hits[0], map_location="cpu", weights_only=False)


def train_refs():
    refs = {"vmf_clip": {}, "openclip": {}}
    for encoder, stem in ANCHOR_STEM.items():
        for seed in SEEDS:
            j = json.loads((CALIB / stem.format(seed=seed)).read_text())
            refs[encoder][seed] = (j["cc3m_mean_img_norm"], j["cc3m_mean_txt_norm"])
    return refs


def ppk_recall(img_mu, txt_mu, ki, kt, positives, direction):
    ki, kt = ki.to(img_mu.device), kt.to(txt_mu.device)
    dummy_q = torch.zeros(img_mu.shape[0] if direction == "i2t" else txt_mu.shape[0])
    dummy_c = torch.zeros(txt_mu.shape[0] if direction == "i2t" else img_mu.shape[0])
    if direction == "i2t":
        det = score_top1_details(
            lambda s, e: ppk_vmf_logits(img_mu[s:e], txt_mu, ki[s:e], kt),
            query_count=img_mu.shape[0], candidate_count=txt_mu.shape[0],
            positives=positives, query_norm=dummy_q, candidate_norm=dummy_c, chunk_size=CHUNK)
    else:
        det = score_top1_details(
            lambda s, e: ppk_vmf_logits(img_mu, txt_mu[s:e], ki, kt[s:e]).T,
            query_count=txt_mu.shape[0], candidate_count=img_mu.shape[0],
            positives=positives, query_norm=dummy_q, candidate_norm=dummy_c, chunk_size=CHUNK)
    return retrieval_metrics(det["rank"])


@torch.no_grad()
def main():
    refs = train_refs()
    rows = []
    for data_arg, label in base.resolve_dataset_jobs("coco,flickr,wit"):
        records = base.load_records(data_arg, default_split_for_data(data_arg))
        _, image_to_text, text_to_image = base.build_ground_truth(records)
        positives = {"i2t": normalize_positives(image_to_text), "t2i": normalize_positives(text_to_image)}
        for encoder in ("openclip", "vmf_clip"):
            for seed in SEEDS:
                payload = load_cache(encoder, seed, label)
                img_mu = payload["image_mu"].float().to(DEVICE)
                txt_mu = payload["text_mu"].float().to(DEVICE)
                img_n, txt_n = payload["image_norm"].float(), payload["text_norm"].float()
                for calib_source in ("eval", "train"):
                    if calib_source == "eval":
                        img_ref, txt_ref = float(img_n.mean()), float(txt_n.mean())
                    else:
                        img_ref, txt_ref = refs[encoder][seed]
                    ki = ab.norm_to_kappa(img_n, img_ref, c0=C0, d=DIM)
                    kt = ab.norm_to_kappa(txt_n, txt_ref, c0=C0, d=DIM)
                    variants = {"PPK": (ki, kt)}
                    if encoder == "vmf_clip":
                        variants["PPK-shuffled-kappa"] = (ab.make_shuffled(ki, 0), ab.make_shuffled(kt, 1))
                    for variant, (vki, vkt) in variants.items():
                        if encoder == "openclip" and variant != "PPK":
                            continue
                        for direction in ("i2t", "t2i"):
                            m = ppk_recall(img_mu, txt_mu, vki, vkt, positives[direction], direction)
                            rows.append({"dataset": label, "direction": direction, "encoder": encoder,
                                         "seed": seed, "variant": variant, "calib_source": calib_source, **m})
                del img_mu, txt_mu
                if DEVICE.type == "cuda":
                    torch.cuda.empty_cache()
        print(f"done {label}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "table1_extras_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    print("\n=== Table1-style R@10 (3-dataset mean, mean±sd over seeds) ===")
    for encoder, variant in (("openclip", "PPK"), ("vmf_clip", "PPK"), ("vmf_clip", "PPK-shuffled-kappa")):
        for direction in ("i2t", "t2i"):
            for calib_source in ("eval", "train"):
                seedmeans = []
                for seed in SEEDS:
                    v = [r["R@10"] for r in rows if r["encoder"] == encoder and r["variant"] == variant
                         and r["direction"] == direction and r["calib_source"] == calib_source and r["seed"] == seed]
                    if len(v) == 3:
                        seedmeans.append(sum(v) / 3)
                if seedmeans:
                    print(f"  {encoder:9s} {variant:20s} {direction} [{calib_source:5s}]: "
                          f"{st.mean(seedmeans):.4f} ± {st.stdev(seedmeans):.4f}")


if __name__ == "__main__":
    main()
