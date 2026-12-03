#!/usr/bin/env python3
"""Shared evaluation helpers for the probabilistic baselines (Appendix H).

Every baseline is scored with the release's protocol: the same COCO / Flickr30k /
WIT-EN pools and ground truth (lib/retrieval_base, lib/norm_analysis), the same
image preprocessing dataset (lib/table1_ablation.RetrievalImageDataset) and the
same AUROC (lib/table2_confidence_core.binary_auroc). Verification AUROC is
computed on each model's own top-1 pairs (correct = rank of the best positive
is 1), R@k is the fraction of queries whose best positive is within the top k.

Environment variables
  VMF_CLIP_DATA_ROOT            dataset root (default <repo>/data)
  VMF_CLIP_PROB_BASELINES_DIR   where baseline results are written / read
                                (default <repo>/outputs/prob_baselines)
  VMF_CLIP_OPENCLIP_SEED_CKPT   OpenCLIP baseline checkpoint template with {seed}
                                (default logs/openclip_vit_b32_cc3m_baseline_seed{seed}/checkpoints/epoch_30.pt)
  VMF_CLIP_DEVICE               torch device (default cuda if available)
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "lib"
os.environ.setdefault("VMF_CLIP_DATA_ROOT", str(ROOT / "data"))
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

import retrieval_base as base  # noqa: E402
from norm_analysis import default_split_for_data  # noqa: E402
from table1_ablation import RetrievalImageDataset  # noqa: E402,F401  (re-exported)
from table2_confidence_core import binary_auroc  # noqa: E402,F401  (re-exported)

DEVICE = torch.device(os.environ.get("VMF_CLIP_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
RESULTS = Path(os.environ.get("VMF_CLIP_PROB_BASELINES_DIR", ROOT / "outputs" / "prob_baselines"))
OPENCLIP_CKPT = os.environ.get(
    "VMF_CLIP_OPENCLIP_SEED_CKPT",
    str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}" / "checkpoints" / "epoch_30.pt"))
DATA_ROOT = Path(os.environ["VMF_CLIP_DATA_ROOT"])
DATASETS = "coco,flickr,wit"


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


def eval_pools():
    """Yield (label, records, captions, {'i2t','t2i'} -> padded positives) for COCO / Flickr30k / WIT-EN."""
    for data_arg, label in base.resolve_dataset_jobs(DATASETS):
        records = base.load_records(data_arg, default_split_for_data(data_arg))
        captions, i2t, t2i = base.build_ground_truth(records)
        pos = {"i2t": pad_positives(normalize_positives(i2t)), "t2i": pad_positives(normalize_positives(t2i))}
        yield label, records, captions, pos


def details(scores, pos_pad, entropy_scale):
    """Rank of the best positive, top-1 index, top-1/top-2 margin and softmax entropy at `entropy_scale`."""
    best = scores.gather(1, pos_pad.clamp(min=0)).masked_fill(pos_pad < 0, -float("inf")).max(1).values
    rank = (scores > best[:, None]).sum(1) + 1
    top2 = scores.topk(2, dim=1)
    logits = scores * entropy_scale
    logp = logits - torch.logsumexp(logits, 1, keepdim=True)
    H = -(logp.exp() * logp).sum(1)
    return {"rank": rank.cpu(), "top1": top2.indices[:, 0].cpu(),
            "margin": (top2.values[:, 0] - top2.values[:, 1]).cpu(), "H": H.cpu()}


def recall_row(rank, **keys):
    return {**keys, "R@1": float((rank <= 1).float().mean()), "R@5": float((rank <= 5).float().mean()),
            "R@10": float((rank <= 10).float().mean())}


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(title, retr, conf, rules, signals, seeds):
    """Text summary: 3-dataset macro average within seed, mean +/- sd over seeds."""
    def ms(v):
        return np.mean(v), (np.std(v, ddof=1) if len(v) > 1 else 0.0)

    lines = [f"=== {title}, 3-dataset macro-avg, mean±sd over seeds {seeds} ==="]
    agg = defaultdict(list)
    for r in retr:
        agg[(r["rule"], r["direction"], r["seed"])].append(r)
    for rule in rules:
        for direction in ("i2t", "t2i"):
            cells = []
            for k in ("R@1", "R@5", "R@10"):
                m, s = ms([np.mean([x[k] for x in agg[(rule, direction, sd)]]) for sd in seeds])
                cells.append(f"{k} {m:.4f}±{s:.4f}")
            lines.append(f"  retrieval {rule:6s} {direction}: " + "  ".join(cells))
    aggc = defaultdict(list)
    for r in conf:
        aggc[(r["rule"], r["signal"], r["direction"], r["seed"])].append(r["auroc"])
    for rule in rules:
        for name in signals:
            cells = []
            for direction in ("i2t", "t2i"):
                m, s = ms([np.mean(aggc[(rule, name, direction, sd)]) for sd in seeds])
                cells.append(f"{direction} {m:.3f}±{s:.3f}")
            lines.append(f"  AUROC {rule:6s} {name:18s} " + "  ".join(cells))
    return "\n".join(lines)
