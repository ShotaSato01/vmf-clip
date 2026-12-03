#!/usr/bin/env python3
"""Evaluate the fine-tuned PCME++ models (pcmepp_finetune.py, final SWA weights) with the paper's protocol.

Retrieval (R@1/5/10, COCO / Flickr30k / WIT-EN, both directions) under
  * cosine on the mean embeddings, and
  * PCME++'s native closed-form sampled distance (CSD; monotone in the match probability).
Top-1 verification AUROC for the top-1 selected by each rule, with signals
  * pcmepp_query_unc  -sum(sigma_q^2)                         (the official uncertainty measure)
  * pcmepp_pair_unc   -(sum sigma_q^2 + sum sigma_c^2)
  * top1_score, margin, neg_entropy (softmax entropy of the rule's scores; scale 1 for CSD, and
    1/0.07 = 14.286 for cosine because PCME++ does not use the CLIP logit scale).
The Appendix H table uses CSD (query sigma, pair sigma, margin, top-1 score) and cosine (pair sigma).

Usage (repo root): python baselines/pcmepp/eval_pcmepp.py [--seeds 0,1,2]
Input:  $VMF_CLIP_PROB_BASELINES_DIR/pcmepp/finetune/seed{seed}/final_swa.pt
Output: $VMF_CLIP_PROB_BASELINES_DIR/pcmepp/pcmepp_{retrieval,confidence}_ep30.csv, pcmepp_summary_ep30.txt
        ("ep30" is kept from the research file names; the evaluated weights are the final SWA model)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import pcmepp_main  # noqa: E402,F401  (patches open_clip.create_model_and_transforms)
import open_clip  # noqa: E402
import eval_common as E  # noqa: E402

OUT = E.RESULTS / "pcmepp"
SIGNALS = ("pcmepp_query_unc", "pcmepp_pair_unc", "top1_score", "margin", "neg_entropy")


def load(seed):
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", device=E.DEVICE)
    # official fine-tuning recipe (pcmepp_finetune.py): evaluate the SWA model, as the official code does
    ck = torch.load(OUT / "finetune" / f"seed{seed}" / "final_swa.pt", map_location="cpu", weights_only=False)
    sd = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and not [m for m in missing if "pcmepp" in m], (missing, unexpected)
    model.eval()
    return model, pre, open_clip.get_tokenizer("ViT-B-32")


@torch.no_grad()
def encode(model, pre, tok, records, captions, workers):
    mu_i, ls_i, mu_t, ls_t = [], [], [], []
    for x in DataLoader(E.RetrievalImageDataset(records, pre), batch_size=256, num_workers=workers):
        with torch.autocast(E.DEVICE.type, dtype=torch.bfloat16):
            o = model(image=x.to(E.DEVICE))
        mu_i.append(o["image_features"].float()); ls_i.append(o["image_logsig"].float())
    for s in range(0, len(captions), 512):
        with torch.autocast(E.DEVICE.type, dtype=torch.bfloat16):
            o = model(text=tok(captions[s:s + 512]).to(E.DEVICE))
        mu_t.append(o["text_features"].float()); ls_t.append(o["text_logsig"].float())
    return (torch.nn.functional.normalize(torch.cat(mu_i), dim=-1), torch.cat(ls_i),
            torch.nn.functional.normalize(torch.cat(mu_t), dim=-1), torch.cat(ls_t))


def csd_scores(q_mu, q_ls, c_mu, c_ls):
    """-CSD (higher = closer): -(||mu_q - mu_c||^2 + sum(sigma_q^2 + sigma_c^2))."""
    mu_d = (2 - 2 * q_mu @ c_mu.T).clamp_min(0)  # unit-norm means
    sig = q_ls.exp().sum(1, keepdim=True) + c_ls.exp().sum(1)[None, :]
    return -(mu_d + sig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    retr, conf = [], []
    for label, records, captions, pos in E.eval_pools():
        for seed in seeds:
            model, pre, tok = load(seed)
            mi, li, mt, lt = encode(model, pre, tok, records, captions, args.workers)
            del model
            unc = {"image": li.exp().sum(1), "text": lt.exp().sum(1)}
            for direction, (qm, ql, cm, cl, qt, ct) in {"i2t": (mi, li, mt, lt, "image", "text"),
                                                        "t2i": (mt, lt, mi, li, "text", "image")}.items():
                for rule in ("cosine", "csd"):
                    S = qm @ cm.T if rule == "cosine" else csd_scores(qm, ql, cm, cl)
                    d = E.details(S, pos[direction], 14.286 if rule == "cosine" else 1.0)
                    r = d["rank"]
                    retr.append(E.recall_row(r, dataset=label, seed=seed, direction=direction, rule=rule))
                    correct = r == 1
                    top1 = d["top1"].to(E.DEVICE)
                    sig = {"pcmepp_query_unc": -unc[qt], "pcmepp_pair_unc": -(unc[qt] + unc[ct][top1]),
                           "top1_score": S.gather(1, top1[:, None]).squeeze(1), "margin": d["margin"],
                           "neg_entropy": -d["H"]}
                    for name, v in sig.items():
                        conf.append({"dataset": label, "seed": seed, "direction": direction, "rule": rule,
                                     "signal": name, "auroc": E.binary_auroc(v.float().cpu(), correct)})
            print(f"[{label}] seed {seed} done", flush=True)

    E.write_csv(OUT / "pcmepp_retrieval_ep30.csv", retr)
    E.write_csv(OUT / "pcmepp_confidence_ep30.csv", conf)
    text = E.summarize("PCME++ (ep30)", retr, conf, ("cosine", "csd"), SIGNALS, seeds)
    (OUT / "pcmepp_summary_ep30.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
