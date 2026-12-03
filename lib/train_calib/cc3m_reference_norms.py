#!/usr/bin/env python3
"""Training-set (CC3M validation shards) mean pre-normalized feature norms.

The paper's calibration convention fixes the reference norm n-bar per modality
to its training-set mean, estimated once over held-out CC3M data with the
frozen encoders; no test-set statistic enters any reported quantity. This
script computes those means (12,000 pairs, first shards in order) and the
resulting beta = n_bar * (1 - c0) / c0 for each seed of one encoder family.

Writes results/calibration/cc3m_norms_{openclip|vmf}_seed{N}.json, which every
lib/train_calib/ script reads.

Usage (from the repository root, checkpoints in logs/ under default names):
    python lib/train_calib/cc3m_reference_norms.py --encoder openclip
    python lib/train_calib/cc3m_reference_norms.py --encoder vmf
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "lib"
SRC = ROOT / "vMF_CLIP" / "src"
sys.path.insert(0, str(EVAL_DIR))
import table1_ablation as ab  # noqa: E402

C0 = 0.3
MAX_SAMPLES = 12000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = Path(os.environ.get("VMF_CLIP_DATA_ROOT", ROOT / "data"))
OUT_DIR = ROOT / "results" / "calibration"

CKPT_TEMPLATES = {
    "openclip": os.environ.get(
        "VMF_CLIP_OPENCLIP_SEED_CKPT",
        str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}" / "checkpoints" / "epoch_30.pt"),
    ),
    "vmf": os.environ.get(
        "VMF_CLIP_SEED_CKPT",
        str(ROOT / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}" / "checkpoints" / "epoch_30.pt"),
    ),
}


@torch.no_grad()
def norms_over_cc3m(model, preprocess, tok, max_samples=MAX_SAMPLES, batch=128):
    tars = sorted(glob.glob(str(DATA_ROOT / "cc3m" / "cc3m-validation-*.tar")))
    assert tars, f"no CC3M validation shards found under {DATA_ROOT / 'cc3m'}"
    img_norms, txt_norms, img_buf, txt_buf = [], [], [], []

    def flush():
        if not img_buf:
            return
        imgs = torch.stack(img_buf).to(DEVICE)
        toks = tok(txt_buf).to(DEVICE)
        raw_i = model.encode_image(imgs, normalize=False).float()
        raw_t = model.encode_text(toks, normalize=False).float()
        img_norms.append(raw_i.norm(dim=-1).cpu())
        txt_norms.append(raw_t.norm(dim=-1).cpu())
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
                if n >= max_samples:
                    break
        if n >= max_samples:
            break
    flush()
    return torch.cat(img_norms), torch.cat(txt_norms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("openclip", "vmf"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--c0", type=float, default=C0)
    args = parser.parse_args()

    ratio = (1.0 - args.c0) / args.c0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        ckpt = Path(CKPT_TEMPLATES[args.encoder].format(seed=seed))
        print(f"seed {seed}: loading {ckpt}", flush=True)
        model, tokenizer, preprocess, _, _, name = ab.load_model(
            source_path=SRC, model_path=ab.resolve_checkpoint_path(str(ckpt)),
            model_name_cli=None, device=DEVICE,
        )
        model.eval()
        img_n, txt_n = norms_over_cc3m(model, preprocess, tokenizer)
        out = {
            "seed": seed, "ckpt": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
            "model": name,
            "c0": args.c0, "ratio": ratio, "n_samples": int(img_n.numel()),
            "cc3m_mean_img_norm": float(img_n.mean()),
            "cc3m_mean_txt_norm": float(txt_n.mean()),
            "beta_image": float(img_n.mean()) * ratio,
            "beta_text": float(txt_n.mean()) * ratio,
        }
        print(json.dumps(out, indent=2), flush=True)
        (OUT_DIR / f"cc3m_norms_{args.encoder}_seed{seed}.json").write_text(json.dumps(out, indent=2))
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
