#!/usr/bin/env python3
"""Evaluate ProLIP checkpoints (train_prolip.sh, official code) with the paper's protocol (Appendix H).

Retrieval (R@1/5/10, COCO / Flickr30k / WIT-EN, both directions) under
  * cosine on the mean embeddings (the official ProLIP retrieval evaluation, zero_shot_unc.run_ret), and
  * ProLIP's native PPCL score  mu_q.mu_c - sum(exp(std_q) + exp(std_c)) / 2  (loss.get_prolip_logits without
    the positive scale and bias, which do not change the ranking).
Top-1 verification AUROC for the top-1 selected by each rule, with signals
  * prolip_query_unc  -sum(exp(std_q))                    (the official uncertainty measure, run_ret)
  * prolip_pair_unc   -(sum exp(std_q) + sum exp(std_c))
  * top1_score, margin, neg_entropy (softmax entropy of the rule's scores at the trained logit scale).
The Appendix H table uses the cosine rule (query sigma, pair sigma, entropy, margin, top-1 score).

Requires the patched official ProLIP source on PYTHONPATH (see README.md).

Usage (repo root):
  PYTHONPATH=$PROLIP_SRC/src python baselines/prolip/eval_prolip.py --epoch 30
Outputs: $VMF_CLIP_PROB_BASELINES_DIR/prolip/prolip_{retrieval,confidence}_ep30.csv, prolip_summary_ep30.txt
Checkpoint template: $VMF_CLIP_PROLIP_SEED_CKPT (with {seed} and {epoch};
  default logs/prolip_vit_b32_cc3m_seed{seed}/checkpoints/epoch_{epoch}.pt)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_common as E  # noqa: E402

import prolip  # noqa: E402  (official ProLIP package, patched with ViT-B-32-ProLIP.json)

MODEL = "ViT-B-32-ProLIP"
CKPT = os.environ.get(
    "VMF_CLIP_PROLIP_SEED_CKPT",
    str(E.ROOT / "logs" / "prolip_vit_b32_cc3m_seed{seed}" / "checkpoints" / "epoch_{epoch}.pt"))
OUT = E.RESULTS / "prolip"
SIGNALS = ("prolip_query_unc", "prolip_pair_unc", "top1_score", "margin", "neg_entropy")


def load(seed, epoch):
    model, _, pre = prolip.create_model_and_transforms(MODEL, device=E.DEVICE)
    ck = torch.load(CKPT.format(seed=seed, epoch=epoch), map_location="cpu", weights_only=False)
    sd = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, pre, prolip.get_tokenizer(MODEL)


@torch.no_grad()
def encode(model, pre, tok, records, captions, workers):
    mu_i, ls_i, mu_t, ls_t = [], [], [], []
    for x in DataLoader(E.RetrievalImageDataset(records, pre), batch_size=256, num_workers=workers):
        with torch.autocast(E.DEVICE.type, dtype=torch.bfloat16):
            o = model(image=x.to(E.DEVICE))["image_features"]
        mu_i.append(o["mean"].float()); ls_i.append(o["std"].float())
    for s in range(0, len(captions), 512):
        with torch.autocast(E.DEVICE.type, dtype=torch.bfloat16):
            o = model(text=tok(captions[s:s + 512]).to(E.DEVICE))["text_features"]
        mu_t.append(o["mean"].float()); ls_t.append(o["std"].float())
    return torch.cat(mu_i), torch.cat(ls_i), torch.cat(mu_t), torch.cat(ls_t)


def ppcl_scores(q_mu, q_ls, c_mu, c_ls):
    """ProLIP's PPCL logit up to its positive scale and bias: mu_q.mu_c - sum(exp(std_q) + exp(std_c)) / 2."""
    sig = q_ls.exp().sum(1, keepdim=True) + c_ls.exp().sum(1)[None, :]
    return q_mu @ c_mu.T - sig / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    retr, conf = [], []
    for label, records, captions, pos in E.eval_pools():
        for seed in seeds:
            model, pre, tok = load(seed, args.epoch)
            scale = float(model.logit_scale.exp())
            mi, li, mt, lt = encode(model, pre, tok, records, captions, args.workers)
            del model
            unc = {"image": li.exp().sum(1), "text": lt.exp().sum(1)}
            for direction, (qm, ql, cm, cl, qt, ct) in {"i2t": (mi, li, mt, lt, "image", "text"),
                                                        "t2i": (mt, lt, mi, li, "text", "image")}.items():
                for rule in ("cosine", "ppcl"):
                    S = qm @ cm.T if rule == "cosine" else ppcl_scores(qm, ql, cm, cl)
                    d = E.details(S, pos[direction], scale)
                    r = d["rank"]
                    retr.append(E.recall_row(r, dataset=label, seed=seed, direction=direction, rule=rule))
                    correct = r == 1
                    top1 = d["top1"].to(E.DEVICE)
                    sig = {"prolip_query_unc": -unc[qt], "prolip_pair_unc": -(unc[qt] + unc[ct][top1]),
                           "top1_score": S.gather(1, top1[:, None]).squeeze(1), "margin": d["margin"],
                           "neg_entropy": -d["H"]}
                    for name, v in sig.items():
                        conf.append({"dataset": label, "seed": seed, "direction": direction, "rule": rule,
                                     "signal": name, "auroc": E.binary_auroc(v.float().cpu(), correct)})
            print(f"[{label}] seed {seed} done (logit scale {scale:.2f})", flush=True)

    tag = f"ep{args.epoch}"
    E.write_csv(OUT / f"prolip_retrieval_{tag}.csv", retr)
    E.write_csv(OUT / f"prolip_confidence_{tag}.csv", conf)
    text = E.summarize(f"ProLIP ({tag})", retr, conf, ("cosine", "ppcl"), SIGNALS, seeds)
    (OUT / f"prolip_summary_{tag}.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
