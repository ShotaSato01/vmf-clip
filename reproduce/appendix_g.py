#!/usr/bin/env python3
"""Appendix G (Table Ap.8): the NormTemp norm-as-temperature baseline.

Evaluates the three NormTemp seeds (trained with
`--normtemp-baseline`, see reproduce/README.md "Training") on COCO / Flickr30k / WIT-EN
under three retrieval scores:

  cosine     plain cosine on the L2-normalized NormTemp features
  ppk        PPK applied post hoc, with kappa reconstructed from the
             pre-normalized norms (c0 = 0.3; reference norms are estimated
             once over 12,000 held-out CC3M validation pairs, the paper's
             train-calib convention)
  normtemp   the native NormTemp score, cos(theta) scaled by the two
             calibrated relative norms c_i * c_j

and prints Table Ap.8 (R@1 / R@10, 3-dataset macro average, mean +/- sd over
seeds). The OpenCLIP-Cosine and vMF-PPK reference rows of Table Ap.8 repeat
Table 1 of the main paper (reproduce/table1.py).

Usage (repo root): python reproduce/appendix_g.py [--seeds 0 1 2]
Checkpoint template: $VMF_CLIP_NORMTEMP_SEED_CKPT
  (default: logs/normtemp_vit_b32_cc3m_c03_seed{seed}/checkpoints/epoch_30.pt)
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import statistics as st
import sys
import tarfile
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "lib"
SRC = ROOT / "vMF_CLIP" / "src"
OUT = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs")) / "appendix_g"

os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(SRC))

import retrieval_base as base  # noqa: E402
import table1_ablation as ab  # noqa: E402
from norm_analysis import default_split_for_data  # noqa: E402
from table2_confidence_core import retrieval_metrics, score_top1_details  # noqa: E402
from vmf_clip.loss import ppk_vmf_logits  # noqa: E402

C0 = 0.3
CHUNK = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_TEMPLATE = os.environ.get(
    "VMF_CLIP_NORMTEMP_SEED_CKPT",
    str(ROOT / "logs" / "normtemp_vit_b32_cc3m_c03_seed{seed}" / "checkpoints" / "epoch_30.pt"))
DATASETS = ("coco", "flickr", "wit")
MAX_CC3M = 12000


@torch.no_grad()
def cc3m_mean_norms(model, preprocess, tok, batch=64):
    """CC3M-val mean pre-normalized norms (the paper's train-calib reference)."""
    tars = sorted(glob.glob(str(Path(os.environ["VMF_CLIP_DATA_ROOT"]) / "cc3m" / "cc3m-validation-*.tar")))
    assert tars, "no CC3M validation shards found"
    img_norms, txt_norms, img_buf, txt_buf = [], [], [], []

    def flush():
        if not img_buf:
            return
        imgs = torch.stack(img_buf).to(DEVICE)
        toks = tok(txt_buf).to(DEVICE)
        img_norms.append(model.encode_image(imgs, normalize=False).float().norm(dim=-1).cpu())
        txt_norms.append(model.encode_text(toks, normalize=False).float().norm(dim=-1).cpu())
        img_buf.clear(); txt_buf.clear()

    n = 0
    for tpath in tars:
        with tarfile.open(tpath) as tf:
            members = {m.name: m for m in tf.getmembers()}
            stems = sorted({Path(k).stem for k in members if k.endswith(".jpg")})
            for stem in stems:
                jm, tm = members.get(stem + ".jpg"), members.get(stem + ".txt")
                if jm is None or tm is None:
                    continue
                try:
                    img = Image.open(io.BytesIO(tf.extractfile(jm).read())).convert("RGB")
                    cap = tf.extractfile(tm).read().decode("utf-8").strip()
                except Exception:
                    continue
                if not cap:
                    continue
                img_buf.append(preprocess(img)); txt_buf.append(cap); n += 1
                if len(img_buf) >= batch:
                    flush()
                if n >= MAX_CC3M:
                    break
        if n >= MAX_CC3M:
            break
    flush()
    return float(torch.cat(img_norms).mean()), float(torch.cat(txt_norms).mean())


def norm_to_c(norm: torch.Tensor, reference_norm: float, c0: float = C0) -> torch.Tensor:
    """Bounded relative-norm mapping c = n / (n + beta), beta = ref (1 - c0) / c0."""
    beta = reference_norm * (1.0 - c0) / c0
    return (norm / (norm + beta)).clamp(min=1e-6, max=1.0 - 1e-6)


def details(score_fn, nq, nc, positives):
    return score_top1_details(score_fn, query_count=nq, candidate_count=nc, positives=positives,
                              query_norm=torch.zeros(nq), candidate_norm=torch.zeros(nc), chunk_size=CHUNK)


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


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    rows = []
    for seed in args.seeds:
        ckpt = CKPT_TEMPLATE.format(seed=seed)
        print(f"loading NormTemp seed {seed}: {ckpt}", flush=True)
        model, tok, pp, _, meta, name = ab.load_model(
            source_path=SRC, model_path=ab.resolve_checkpoint_path(ckpt),
            model_name_cli=None, device=DEVICE)
        model.eval()
        img_ref, txt_ref = cc3m_mean_norms(model, pp, tok)
        print(f"  seed{seed}: CC3M reference norms img={img_ref:.4f} txt={txt_ref:.4f}", flush=True)

        for data_arg, label in base.resolve_dataset_jobs(",".join(DATASETS)):
            records = base.load_records(data_arg, default_split_for_data(data_arg))
            captions, i2t_gt, t2i_gt = base.build_ground_truth(records)
            pos_i2t, pos_t2i = normalize_positives(i2t_gt), normalize_positives(t2i_gt)
            _, img_mu, img_n = ab.encode_raw_image_features(model, records, pp, 64, 4, DEVICE)
            _, txt_mu, txt_n = ab.encode_raw_text_features(model, tok, captions, 64, DEVICE)
            dim = int(img_mu.shape[1])
            img_mu, txt_mu = img_mu.float().to(DEVICE), txt_mu.float().to(DEVICE)
            img_n, txt_n = img_n.float(), txt_n.float()

            ki = ab.norm_to_kappa(img_n, img_ref, c0=C0, d=dim).to(DEVICE)
            kt = ab.norm_to_kappa(txt_n, txt_ref, c0=C0, d=dim).to(DEVICE)
            ci = norm_to_c(img_n, img_ref).to(DEVICE)
            ct = norm_to_c(txt_n, txt_ref).to(DEVICE)

            scores = {
                "cosine": (
                    lambda s, e: img_mu[s:e] @ txt_mu.T,
                    lambda s, e: txt_mu[s:e] @ img_mu.T,
                ),
                "ppk": (
                    lambda s, e: ppk_vmf_logits(img_mu[s:e], txt_mu, ki[s:e], kt),
                    lambda s, e: ppk_vmf_logits(img_mu, txt_mu[s:e], ki, kt[s:e]).T,
                ),
                "normtemp": (
                    lambda s, e: (img_mu[s:e] @ txt_mu.T) * ci[s:e, None] * ct[None, :],
                    lambda s, e: (txt_mu[s:e] @ img_mu.T) * ct[s:e, None] * ci[None, :],
                ),
            }
            for score, (fn_i2t, fn_t2i) in scores.items():
                det_i = details(fn_i2t, img_mu.shape[0], txt_mu.shape[0], pos_i2t)
                det_t = details(fn_t2i, txt_mu.shape[0], img_mu.shape[0], pos_t2i)
                for d, det in (("i2t", det_i), ("t2i", det_t)):
                    rows.append({"seed": seed, "score": score, "dataset": label,
                                 "direction": d, **retrieval_metrics(det["rank"])})
            del img_mu, txt_mu
            torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
            print(f"  scored seed{seed} {label}", flush=True)
        del model
        torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

    OUT.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "normtemp_per_dataset.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def macro(score, direction, metric):
        per_seed = []
        for seed in args.seeds:
            v = [r[metric] for r in rows
                 if r["seed"] == seed and r["score"] == score and r["direction"] == direction]
            per_seed.append(sum(v) / len(v))
        mean = st.mean(per_seed)
        sd = st.stdev(per_seed) if len(per_seed) > 1 else 0.0
        return f"{mean:.3f}+-{sd:.3f}"

    print("\n=== Table Ap.8: NormTemp rows (3-dataset macro avg, mean+-sd over seeds) ===")
    print(f"{'Score':<10} {'I2T R@1':<14} {'I2T R@10':<14} {'T2I R@1':<14} {'T2I R@10':<14}")
    for score, label in (("cosine", "Cosine"), ("ppk", "PPK"), ("normtemp", "NormTemp")):
        print(f"{label:<10} {macro(score, 'i2t', 'R@1'):<14} {macro(score, 'i2t', 'R@10'):<14} "
              f"{macro(score, 't2i', 'R@1'):<14} {macro(score, 't2i', 'R@10'):<14}")
    print("\nReference rows (OpenCLIP Cosine, vMF-CLIP PPK): reproduce/table1.py")
    print(f"per-dataset CSV: {OUT / 'normtemp_per_dataset.csv'}")


if __name__ == "__main__":
    main()
