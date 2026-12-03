#!/usr/bin/env python3
"""Train-beta recompute of Appendix C (other backbones, single seed).

Encodes CC3M-val (12k, for the train-set reference norms) and the three
evaluation datasets with one OpenCLIP and one vMF-CLIP checkpoint of the same
backbone, then reports Table-1 style R@10 (3-dataset average) for all
encoder--score rows under both beta sources (train = CC3M, the paper's
convention; eval = per-dataset mean norm, robustness comparison). Shuffle
seeds 0/1 as in the main Table-1 pipeline. The main Appendix C table itself is
produced by lib/table1_ablation.py; this script is the calibration cross-check
plus a from-scratch reproduction path that needs no embedding cache.

Usage (repo root, ViT-B/16 example):
    python reproduce/appendix_c.py \
      --openclip-ckpt logs/openclip_vit_b16_cc3m_baseline_seed0/checkpoints/epoch_30.pt \
      --vmf-ckpt logs/vmf_clip_vit_b16_cc3m_c03_seed0/checkpoints/epoch_30.pt \
      --tag vit_b16
"""
from __future__ import annotations

import argparse
import glob
import io
import json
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
CHUNK = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_CC3M = 12000


@torch.no_grad()
def cc3m_mean_norms(model, preprocess, tok, batch=64):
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


def details(score_fn, nq, nc, positives):
    return score_top1_details(score_fn, query_count=nq, candidate_count=nc, positives=positives,
                              query_norm=torch.zeros(nq), candidate_norm=torch.zeros(nc), chunk_size=CHUNK)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openclip-ckpt", required=True)
    parser.add_argument("--vmf-ckpt", required=True)
    parser.add_argument("--tag", default="backbone", help="label used in output filenames")
    args = parser.parse_args()
    ckpts = {"openclip": Path(args.openclip_ckpt), "vmf_clip": Path(args.vmf_ckpt)}

    rows = []
    payloads = {}
    refs_train = {}
    dims = {}
    for encoder, ckpt in ckpts.items():
        print(f"loading {encoder}: {ckpt}", flush=True)
        model, tok, pp, _, _, name = ab.load_model(
            source_path=SRC, model_path=ab.resolve_checkpoint_path(str(ckpt)),
            model_name_cli=None, device=DEVICE)
        model.eval()
        print(f"  model={name}; computing CC3M means...", flush=True)
        refs_train[encoder] = cc3m_mean_norms(model, pp, tok)
        print(f"  cc3m means img={refs_train[encoder][0]:.4f} txt={refs_train[encoder][1]:.4f}", flush=True)
        for data_arg, label in base.resolve_dataset_jobs("coco,flickr,wit"):
            records = base.load_records(data_arg, default_split_for_data(data_arg))
            captions, i2t_gt, t2i_gt = base.build_ground_truth(records)
            _, img_mu, img_n = ab.encode_raw_image_features(model, records, pp, 64, 4, DEVICE)
            _, txt_mu, txt_n = ab.encode_raw_text_features(model, tok, captions, 64, DEVICE)
            dims[encoder] = int(img_mu.shape[1])
            payloads[(encoder, label)] = {
                "img_mu": img_mu, "txt_mu": txt_mu, "img_n": img_n, "txt_n": txt_n,
                "pos_i2t": normalize_positives(i2t_gt), "pos_t2i": normalize_positives(t2i_gt),
            }
            print(f"  encoded {label}", flush=True)
        del model
        torch.cuda.empty_cache() if DEVICE.type == "cuda" else None

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}_cc3m_refs.json").write_text(json.dumps(
        {k: {"img": v[0], "txt": v[1]} for k, v in refs_train.items()}, indent=1))

    for encoder in ckpts:
        dim = dims[encoder]
        for label in ("coco", "flickr", "wit"):
            p = payloads[(encoder, label)]
            img_mu, txt_mu = p["img_mu"].float().to(DEVICE), p["txt_mu"].float().to(DEVICE)
            img_n, txt_n = p["img_n"].float(), p["txt_n"].float()

            det_i = details(lambda s, e: img_mu[s:e] @ txt_mu.T, img_mu.shape[0], txt_mu.shape[0], p["pos_i2t"])
            det_t = details(lambda s, e: txt_mu[s:e] @ img_mu.T, txt_mu.shape[0], img_mu.shape[0], p["pos_t2i"])
            for d, det in (("i2t", det_i), ("t2i", det_t)):
                rows.append({"encoder": encoder, "score": "cosine", "calib_source": "-",
                             "dataset": label, "direction": d, **retrieval_metrics(det["rank"])})

            for calib_source in ("eval", "train"):
                if calib_source == "eval":
                    img_ref, txt_ref = float(img_n.mean()), float(txt_n.mean())
                else:
                    img_ref, txt_ref = refs_train[encoder]
                ki = ab.norm_to_kappa(img_n, img_ref, c0=C0, d=dim)
                kt = ab.norm_to_kappa(txt_n, txt_ref, c0=C0, d=dim)
                variants = {"ppk": (ki, kt)}
                if encoder == "vmf_clip":
                    variants["ppk_shuffled_kappa"] = (ab.make_shuffled(ki, 0), ab.make_shuffled(kt, 1))
                for score, (vki, vkt) in variants.items():
                    vki_d, vkt_d = vki.to(DEVICE), vkt.to(DEVICE)
                    det_i = details(lambda s, e: ppk_vmf_logits(img_mu[s:e], txt_mu, vki_d[s:e], vkt_d),
                                    img_mu.shape[0], txt_mu.shape[0], p["pos_i2t"])
                    det_t = details(lambda s, e: ppk_vmf_logits(img_mu, txt_mu[s:e], vki_d, vkt_d[s:e]).T,
                                    txt_mu.shape[0], img_mu.shape[0], p["pos_t2i"])
                    for d, det in (("i2t", det_i), ("t2i", det_t)):
                        rows.append({"encoder": encoder, "score": score, "calib_source": calib_source,
                                     "dataset": label, "direction": d, **retrieval_metrics(det["rank"])})
            del img_mu, txt_mu
            torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
            print(f"scored {encoder} {label}", flush=True)

    import csv as _csv
    keys = sorted({k for r in rows for k in r})
    with open(OUT / f"{args.tag}_per_dataset.csv", "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    print(f"\n=== Appendix C style (3-dataset avg R@10, {args.tag}) ===")
    def avg(enc, score, beta):
        out = []
        for d in ("i2t", "t2i"):
            v = [r["R@10"] for r in rows if r["encoder"] == enc and r["score"] == score
                 and r["calib_source"] == beta and r["direction"] == d]
            out.append(st.mean(v))
        return out
    for enc, score, beta, lbl in (
        ("openclip", "cosine", "-", "OpenCLIP Cosine"),
        ("openclip", "ppk", "eval", "OpenCLIP PPK [eval]"),
        ("openclip", "ppk", "train", "OpenCLIP PPK [train]"),
        ("vmf_clip", "cosine", "-", "vMF Cosine (=const)"),
        ("vmf_clip", "ppk", "eval", "vMF PPK [eval]"),
        ("vmf_clip", "ppk", "train", "vMF PPK [train]"),
        ("vmf_clip", "ppk_shuffled_kappa", "eval", "vMF shuf [eval]"),
        ("vmf_clip", "ppk_shuffled_kappa", "train", "vMF shuf [train]"),
    ):
        i2t, t2i = avg(enc, score, beta)
        print(f"  {lbl:22s} I2T {i2t:.4f}  T2I {t2i:.4f}")


if __name__ == "__main__":
    main()
