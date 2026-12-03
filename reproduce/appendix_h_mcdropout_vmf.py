#!/usr/bin/env python3
"""Appendix H "Probabilistic Baselines", paragraph "MC Dropout on vMF-CLIP".

Applies MC Dropout to the vMF-CLIP encoder with the protocol of the OpenCLIP MC Dropout row of
Table 2 (lib/table2_confidence_benchmark.py): dropout / attention-dropout modules at p = 0.2,
50 stochastic passes (torch seed 10000 + pass), confidence = fraction of passes voting for the
modal top-1. Votes are collected under cosine and under PPK retrieval (kappa from each pass's own
norms, held-out CC3M reference norms). Verification AUROC is computed against the deterministic
top-1 correctness of the same retrieval rule from the shared embedding cache.
Paper: AUROC 0.712±0.002 / 0.748±0.012 (cosine) and 0.729±0.003 / 0.749±0.008 (PPK), I2T / T2I,
three-dataset macro-average, mean ± sd over seeds.

Cost: 50 full encodings of COCO / Flickr30k / WIT-EN per seed (about 25 min per seed on one
A6000-class GPU). Votes are cached per (seed, dataset) under
outputs/train_calib/camera_ready/mcd_vmf_votes/, so interrupted runs resume.

Inputs: vMF-CLIP epoch-30 checkpoints (VMF_CLIP_SEED_CKPT), embedding cache and anchors
(reproduce/prepare.py). Output: outputs/train_calib/camera_ready/mcd_vmf_per_seed.csv.

Usage (repo root): python reproduce/appendix_h_mcdropout_vmf.py [--seeds 0 1 2] [--force]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402
from table2_confidence_benchmark import enable_mc_dropout  # noqa: E402
from table2_confidence_core import top1_vote_consistency  # noqa: E402

PASSES, DROPOUT = 50, 0.2
VOTES = cr.OUT / "mcd_vmf_votes"
PER_SEED = cr.OUT / "mcd_vmf_per_seed.csv"


def collect_votes(seed, records, captions, ir, tr):
    ckpt = cr.CKPT_TEMPLATE["vmf_clip"].format(seed=seed)
    model, tokenizer, preprocess, _, _, _ = cr.ab.load_model(
        source_path=cr.ROOT / "vMF_CLIP" / "src", model_path=cr.ab.resolve_checkpoint_path(ckpt),
        model_name_cli=None, device=cr.DEVICE)
    enable_mc_dropout(model, DROPOUT)
    votes = defaultdict(list)
    for k in range(PASSES):
        torch.manual_seed(10_000 + k)
        torch.cuda.manual_seed_all(10_000 + k)
        _, im, inorm = cr.ab.encode_raw_image_features(model, records, preprocess, 256, 12, cr.DEVICE)
        _, tm, tnorm = cr.ab.encode_raw_text_features(model, tokenizer, captions, 512, cr.DEVICE)
        im, tm = im.float().to(cr.DEVICE), tm.float().to(cr.DEVICE)
        ki = cr.ab.norm_to_kappa(inorm.float().to(cr.DEVICE), ir, c0=cr.C0, d=cr.DIM)
        kt = cr.ab.norm_to_kappa(tnorm.float().to(cr.DEVICE), tr, c0=cr.C0, d=cr.DIM)
        votes["cosine/i2t"].append((im @ tm.T).argmax(1).cpu())
        votes["cosine/t2i"].append((tm @ im.T).argmax(1).cpu())
        votes["ppk/i2t"].append(cr.score_matrix(im, tm, ki, kt, "ppk", True).argmax(1).cpu())
        votes["ppk/t2i"].append(cr.score_matrix(tm, im, kt, ki, "ppk", False).argmax(1).cpu())
        if (k + 1) % 10 == 0:
            print(f"  [seed {seed}] pass {k + 1}/{PASSES}", flush=True)
    del model
    torch.cuda.empty_cache()
    return {key: top1_vote_consistency(v) for key, v in votes.items()}


def compute(seeds, force):
    rows = []
    for data_arg, label in cr.base.resolve_dataset_jobs("coco,flickr,wit"):
        records = cr.base.load_records(data_arg, cr.default_split_for_data(data_arg))
        captions, image_to_text, text_to_image = cr.base.build_ground_truth(records)
        pos = {"i2t": cr.pad_positives(cr.normalize_positives(image_to_text)),
               "t2i": cr.pad_positives(cr.normalize_positives(text_to_image))}
        for seed in seeds:
            ir, tr = cr.train_ref("vmf_clip", seed)
            vote_path = VOTES / f"votes_vmf_seed{seed}_{label}.pt"
            if vote_path.exists() and not force:
                votes = torch.load(vote_path, weights_only=False)
            else:
                votes = collect_votes(seed, records, captions, ir, tr)
                VOTES.mkdir(parents=True, exist_ok=True)
                torch.save(votes, vote_path)
            tw = cr.towers("vmf_clip", seed, label)
            for rule in ("cosine", "ppk"):
                for direction, qt, ct in cr.DIRECTIONS:
                    (q_mu, _, kq), (c_mu, _, kc) = tw[qt], tw[ct]
                    d = cr.details(cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image"), pos[direction], 1.0)
                    rows.append({"dataset": label, "seed": seed, "block": f"vmf_clip/{rule}", "direction": direction,
                                 "signal": "mcd_top1_consistency",
                                 "auroc": cr.binary_auroc(votes[f"{rule}/{direction}"], d["rank"] == 1)})
            print(f"[{label}] seed {seed} done", flush=True)
    cr.write_csv(PER_SEED, rows)


def report():
    rows = cr.read_csv(PER_SEED)
    seeds = sorted({int(r["seed"]) for r in rows})
    agg = defaultdict(list)
    for r in rows:
        agg[(r["block"], r["direction"], int(r["seed"]))].append(float(r["auroc"]))
    print(f"\n=== MC Dropout (50 passes, p=0.2) on vMF-CLIP: verification AUROC, 3-dataset macro-average, "
          f"seeds {seeds} ===")
    for block in ("vmf_clip/cosine", "vmf_clip/ppk"):
        cells = []
        for direction in ("i2t", "t2i"):
            v = [np.mean(agg[(block, direction, s)]) for s in seeds]
            sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
            cells.append(f"{direction.upper()} {np.mean(v):.3f}±{sd:.3f}")
        print(f"  {block:16s} " + "   ".join(cells))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(cr.SEEDS))
    ap.add_argument("--force", action="store_true", help="recompute votes and AUROCs")
    args = ap.parse_args()
    if args.force or not PER_SEED.exists() or \
            {int(r["seed"]) for r in cr.read_csv(PER_SEED)} != set(args.seeds):
        compute(args.seeds, args.force)
    report()


if __name__ == "__main__":
    main()
