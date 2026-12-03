#!/usr/bin/env python3
"""ProbVLM with the OFFICIAL code (probvlm_official.py = verbatim extracts of github.com/ExplainableML/ProbVLM).

Only the data plumbing is ours: CLIP features are precomputed, and `CLIP_Net` is a stub that returns
them, mimicking the official `clip.load(..., loss_type='contrastive')` outputs
(image = unit-norm feature x logit_scale, text = unit-norm feature). Adapter instantiation follows
the official notebook (inp/out 512, hid 256, 3 layers, p_drop 0.05); training calls the official
`train_ProbVLM` with its default arguments (Adam 1e-4, 100 epochs x <=2000 batches, T1=1, T2=5e-2,
cross_modal_lambda=1e-4), batch size 64 (notebook). Uncertainty follows the official
`get_features_uncer_ProbVLM`: u_total = get_GGuncer(mean alpha, mean beta) + epistemic, per dim,
averaged over dims (multi_fwpass_ProbVLM, 15 passes, dropout 0.3).

Settings
  --setting openai_coco : sanity reproduction in the official setting -- frozen OpenAI CLIP ViT-B/32,
                          trained on COCO train2017 pairs, evaluated on COCO val2017 (5k) retrieval.
  --setting cc3m        : our protocol -- frozen CC3M OpenCLIP baseline (seed s), trained on the
                          512k-pair CC3M subset, evaluated on COCO / Flickr30k / WIT-EN.
Metric: OpenCLIP/OpenAI cosine top-1 verification AUROC (as in Table 3).
Signals: {query, pair} x {u (total), au (aleatoric, official get_GGuncer), eu (epistemic)}. binary_auroc drops non-finite
scores, so a NaN AUROC means the uncertainty overflowed to inf/nan for all correct or all incorrect queries
(part of the degeneration).

Usage (repo root; run extract_official.py first):
  python baselines/probvlm/official_check/run_official_probvlm.py --setting cc3m          # needs encode_cc3m_embeddings.py outputs
  python baselines/probvlm/official_check/run_official_probvlm.py --setting openai_coco   # needs encode_openai_coco.py output
Output: $VMF_CLIP_PROB_BASELINES_DIR/probvlm/official_check/official_{setting}_auroc.csv (+ official checkpoints)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
if not (HERE / "probvlm_official.py").exists():
    raise ImportError("probvlm_official.py missing: run extract_official.py <ProbVLM checkout> first (see README.md)")
import probvlm_official as PO  # noqa: E402  (verbatim official code)
import eval_common as P  # noqa: E402  (pools, details, binary_auroc)
from train_eval_probvlm_stable import openclip_payload  # noqa: E402  (shared OpenCLIP eval-embedding cache)

OUT = P.RESULTS / "probvlm" / "official_check"
EMB = P.RESULTS / "probvlm"  # cc3m_{train,validation}_emb_seed{S}.pt from encode_cc3m_embeddings.py
# exp(logit_scale) of the three CC3M OpenCLIP baselines (logs/openclip_vit_b32_cc3m_baseline_seed{S}),
# rounded as used in the paper's run; mimics the official CLIP_Net, which multiplies image features by it.
LOGIT_SCALE = {0: 45.17, 1: 45.10, 2: 44.89}

DEVICE = "cuda"  # the official train_ProbVLM moves batches to CUDA


class StubCLIP(torch.nn.Module):
    """Returns the precomputed (already scaled) features: CLIP_Net(xI, xT) -> (xfI, xfT)."""
    def forward(self, xI, xT):
        return xI, xT


class PairFeatures(Dataset):
    def __init__(self, img, txt, txt2img):
        self.img, self.txt, self.t2i = img, txt, txt2img

    def __len__(self):
        return len(self.txt)

    def __getitem__(self, i):
        return self.img[self.t2i[i]], self.txt[i]


@torch.no_grad()
def modality_uncertainty(net, feats, which, bs=1024):
    """Official multi_fwpass_ProbVLM + get_features_uncer_ProbVLM aggregation for one modality.
    The two adapters are independent, so the other modality gets a 1-row dummy input."""
    parts = {"au": [], "eu": [], "u": []}
    for s in range(0, len(feats), bs):
        x = feats[s:s + bs].to(DEVICE)
        if which == "image":
            (_, a, b, v), _ = PO.multi_fwpass_ProbVLM(net, x, x[:1])
        else:
            _, (_, a, b, v) = PO.multi_fwpass_ProbVLM(net, x[:1], x)
        au = PO.get_GGuncer(a, b)
        parts["au"].append(au.mean(1).cpu()); parts["eu"].append(v.mean(1).cpu())
        parts["u"].append((au + v).mean(1).cpu())
    return {k: torch.cat(v) for k, v in parts.items()}


def per_modality_uncertainty(net, img, txt):
    return {"image": modality_uncertainty(net, img, "image"), "text": modality_uncertainty(net, txt, "text")}


def train(train_img, train_txt, t2i, val_img, val_txt, val_t2i, seed, tag):
    torch.manual_seed(seed); np.random.seed(seed)
    net = PO.BayesCap_for_CLIP(inp_dim=512, out_dim=512, hid_dim=256, num_layers=3, p_drop=0.05)
    tl = DataLoader(PairFeatures(train_img, train_txt, t2i), batch_size=64, shuffle=True, num_workers=4)
    vl = DataLoader(PairFeatures(val_img, val_txt, val_t2i), batch_size=64, shuffle=False, num_workers=2)
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = str(OUT / f"ckpt_{tag}")
    if os.environ.get("REUSE_CKPT") and Path(ckpt + "_last.pth").exists() and Path(ckpt + "_done").exists():
        net.load_state_dict(torch.load(ckpt + "_best.pth", map_location=DEVICE))
        return net.to(DEVICE)
    PO.train_ProbVLM(StubCLIP(), net, tl, vl, Cri=PO.TempCombLoss(), device=DEVICE,
                     dtype=torch.cuda.FloatTensor, ckpt_path=ckpt)  # official default arguments
    Path(ckpt + "_done").touch()  # official loop finished all epochs
    net.load_state_dict(torch.load(ckpt + "_best.pth", map_location=DEVICE))
    return net.to(DEVICE)


def evaluate(net, label, img, txt, positives, rows, tag, seed):
    U = per_modality_uncertainty(net, img, txt)
    img_n, txt_n = torch.nn.functional.normalize(img, dim=-1).to(DEVICE), torch.nn.functional.normalize(txt, dim=-1).to(DEVICE)
    for direction, q, c, qt, ct in (("i2t", img_n, txt_n, "image", "text"), ("t2i", txt_n, img_n, "text", "image")):
        d = P.details(q @ c.T, positives[direction], 1.0)
        correct, sel = d["rank"] == 1, d["top1"]
        for comp in ("u", "au", "eu"):
            for scope, unc in (("query", U[qt][comp]), ("pair", U[qt][comp] + U[ct][comp][sel])):
                rows.append({"setting": tag, "seed": seed, "dataset": label, "direction": direction,
                             "signal": f"{scope}_{comp}", "auroc": P.binary_auroc(-unc.double(), correct)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=["openai_coco", "cc3m"], required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    rows = []
    if args.setting == "openai_coco":
        feats = torch.load(OUT / "openai_coco_features.pt", weights_only=False)
        scale = feats["logit_scale"]
        tr_i, tr_t = feats["train_img"] * scale, feats["train_txt"]
        va_i, va_t = feats["val_img"] * scale, feats["val_txt"]
        net = train(tr_i, tr_t, feats["train_t2i"], va_i, va_t, feats["val_t2i"], 0, "openai_coco_seed0")
        coco_arg = P.base.resolve_dataset_jobs("coco")[0][0]
        records = P.base.load_records(coco_arg, P.default_split_for_data(coco_arg))
        _, i2t, t2i = P.base.build_ground_truth(records)
        pos = {"i2t": P.pad_positives(P.normalize_positives(i2t)), "t2i": P.pad_positives(P.normalize_positives(t2i))}
        evaluate(net, "coco", va_i, va_t, pos, rows, "openai_coco", 0)
    else:
        for seed in [int(s) for s in args.seeds.split(",")]:
            gamma = LOGIT_SCALE[seed]
            emb = torch.load(EMB / f"cc3m_train_emb_seed{seed}.pt", weights_only=False)
            val = torch.load(EMB / f"cc3m_validation_emb_seed{seed}.pt", weights_only=False)
            n, nv = len(emb["text_mu"]), len(val["text_mu"])
            net = train(emb["image_mu"].float() * gamma, emb["text_mu"].float(), torch.arange(n),
                        val["image_mu"].float() * gamma, val["text_mu"].float(), torch.arange(nv), seed, f"cc3m_seed{seed}")
            for data_arg, label in P.base.resolve_dataset_jobs("coco,flickr,wit"):
                records = P.base.load_records(data_arg, P.default_split_for_data(data_arg))
                _, i2t, t2i = P.base.build_ground_truth(records)
                pos = {"i2t": P.pad_positives(P.normalize_positives(i2t)), "t2i": P.pad_positives(P.normalize_positives(t2i))}
                p = openclip_payload(seed, label, records, P.base.build_ground_truth(records)[0])
                evaluate(net, label, p["image_mu"].float() * gamma, p["text_mu"].float(), pos, rows, "cc3m", seed)
            print(f"seed {seed} done", flush=True)
    out = OUT / f"official_{args.setting}_auroc.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        agg[(r["signal"], r["direction"])].append(r["auroc"])
    for (sig, d), v in sorted(agg.items()):
        print(f"{args.setting} {sig:9s} {d}  mean AUROC {np.mean(v):.3f}  (n={len(v)})")


if __name__ == "__main__":
    main()
