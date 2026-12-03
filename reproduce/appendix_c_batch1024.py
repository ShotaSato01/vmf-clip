#!/usr/bin/env python3
"""Appendix C "Large-Batch Training" (Table Ap. batch).

Evaluates the four batch-1024 runs trained by scripts/train_batch1024.sh (seed 0; OpenCLIP and
vMF-CLIP; lr 5e-4 and lr 5e-4 x sqrt(8) = 1.4e-3) next to the paper's batch-128 seed-0 models,
and prints the table's R@10 (I2T / T2I, three-dataset macro-average) for OpenCLIP + cosine and
vMF-CLIP + PPK. All rows of both scores are written to the CSV.

Calibration: as in the paper, kappa uses c0 = 0.3 and each checkpoint's mean norms over 12,000
held-out CC3M validation pairs (lib/cc3m_val_pairs.py; for the batch-128 models these are the
results/calibration/ anchors). The batch-128 rows are read from the embedding cache
(reproduce/prepare.py); the batch-1024 checkpoints are encoded here and their encodings cached
in outputs/train_calib/camera_ready/batch1024_cache_<run>.pt.

If the runs' out.log files are present, the per-epoch mean training loss is also printed (the
text's "OpenCLIP's loss stays near ln 1024 ~ 6.9 ... at about 6 for some 20 epochs").

Checkpoints: <logs>/<run>/checkpoints/epoch_30.pt with <logs> = $VMF_CLIP_BS1024_LOGS_DIR
(default <repo>/logs) and the run names below (those written by scripts/train_batch1024.sh).
Output: outputs/train_calib/camera_ready/batch1024_retrieval.csv (skipped when it exists;
--force recomputes, reusing the encoding caches).

Usage (repo root): python reproduce/appendix_c_batch1024.py [--force]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402
from cc3m_val_pairs import encode_cc3m_val  # noqa: E402

LOGS = Path(os.environ.get("VMF_CLIP_BS1024_LOGS_DIR", cr.ROOT / "logs"))
RUNS = {  # model key -> (encoder, run name)
    "openclip_bs1024": ("openclip", "openclip_vit_b32_cc3m_bs1024_seed0"),
    "vmf_clip_bs1024": ("vmf_clip", "vmf_clip_vit_b32_cc3m_c03_bs1024_seed0"),
    "openclip_bs1024_lr": ("openclip", "openclip_vit_b32_cc3m_bs1024_lr1.4e-3_seed0"),
    "vmf_clip_bs1024_lr": ("vmf_clip", "vmf_clip_vit_b32_cc3m_c03_bs1024_lr1.4e-3_seed0"),
}
TABLE = (("main setting", "128", "5e-4", "bs128"),
         ("same learning rate", "1024", "5e-4", "bs1024"),
         ("scaled learning rate (x sqrt 8)", "1024", "1.4e-3", "bs1024_lr"))
RETRIEVAL = cr.OUT / "batch1024_retrieval.csv"


def recall_rows(model, towers, pos_all):
    rows = []
    for label, tw in towers.items():
        for direction, qt, ct in cr.DIRECTIONS:
            (q_mu, kq), (c_mu, kc) = tw[qt], tw[ct]
            for rule in ("cosine", "ppk"):
                S = cr.score_matrix(q_mu, c_mu, kq, kc, rule, qt == "image")
                d = cr.details(S, pos_all[label][direction], 1.0)
                r = d["rank"]
                rows.append({"model": model, "dataset": label, "direction": direction, "rule": rule,
                             "R@1": float((r <= 1).float().mean()), "R@5": float((r <= 5).float().mean()),
                             "R@10": float((r <= 10).float().mean())})
    return rows


def to_towers(payload, refs):
    tw = {}
    for side, ref in (("image", refs[0]), ("text", refs[1])):
        mu = payload[f"{side}_mu"].float().to(cr.DEVICE)
        n = payload[f"{side}_norm"].float().to(cr.DEVICE)
        tw[side] = (mu, cr.ab.norm_to_kappa(n, ref, c0=cr.C0, d=cr.DIM))
    return tw


def compute():
    datasets, pos_all = {}, {}
    for data_arg, label in cr.base.resolve_dataset_jobs("coco,flickr,wit"):
        records = cr.base.load_records(data_arg, cr.default_split_for_data(data_arg))
        captions, i2t, t2i = cr.base.build_ground_truth(records)
        datasets[label] = (records, captions)
        pos_all[label] = {"i2t": cr.pad_positives(cr.normalize_positives(i2t)),
                          "t2i": cr.pad_positives(cr.normalize_positives(t2i))}
    rows = []
    for enc in ("openclip", "vmf_clip"):  # batch-128, seed 0, from the shared cache
        refs = cr.train_ref(enc, 0)
        rows += recall_rows(f"{enc}_bs128", {l: to_towers(cr.load_cache(enc, 0, l), refs) for l in datasets}, pos_all)
    for name, (_, run) in RUNS.items():
        cache = cr.OUT / f"batch1024_cache_{name}.pt"
        if cache.exists():
            c = torch.load(cache, weights_only=False)
            print(f"{name}: reusing {cache}", flush=True)
        else:
            ckpt = LOGS / run / "checkpoints" / "epoch_30.pt"
            model, tok, pre, _, _, _ = cr.ab.load_model(
                source_path=cr.ROOT / "vMF_CLIP" / "src", model_path=cr.ab.resolve_checkpoint_path(str(ckpt)),
                model_name_cli=None, device=cr.DEVICE)
            model.eval()
            zi, zt = encode_cc3m_val(model, tok, pre, cr.DEVICE, autocast=False)
            refs = (float(zi.norm(dim=-1).mean()), float(zt.norm(dim=-1).mean()))
            payloads = {}
            for label, (records, captions) in datasets.items():
                _, im, inorm = cr.ab.encode_raw_image_features(model, records, pre, 256, 12, cr.DEVICE)
                _, tm, tnorm = cr.ab.encode_raw_text_features(model, tok, captions, 512, cr.DEVICE)
                payloads[label] = {"image_mu": im, "text_mu": tm, "image_norm": inorm, "text_norm": tnorm}
            c = {"payloads": payloads, "refs": refs}
            cr.OUT.mkdir(parents=True, exist_ok=True)
            torch.save(c, cache)
            del model
            torch.cuda.empty_cache() if cr.DEVICE.type == "cuda" else None
            print(f"{name}: encoded (CC3M reference norms {refs[0]:.4f} / {refs[1]:.4f})", flush=True)
        rows += recall_rows(name, {l: to_towers(p, c["refs"]) for l, p in c["payloads"].items()}, pos_all)
    cr.write_csv(RETRIEVAL, rows)


def epoch_losses(run):
    log = LOGS / run / "out.log"
    if not log.exists():
        return None
    last = {}
    pat = re.compile(r"Train Epoch: (\d+) .* Loss: [\d.]+ \(([\d.]+)\)")
    for line in log.read_text().splitlines():
        m = pat.search(line)
        if m:
            last[int(m.group(1))] = float(m.group(2))
    return [last[e] for e in sorted(last)]


def report():
    rows = cr.read_csv(RETRIEVAL)

    def r10(model, rule):
        return [np.mean([float(r["R@10"]) for r in rows if r["model"] == model and r["rule"] == rule
                         and r["direction"] == d]) for d in ("i2t", "t2i")]

    print("\n=== Table Ap. batch: R@10 (I2T / T2I), three-dataset macro-average, seed 0 ===")
    print(f"{'Setting':34s}{'Batch':>6s}{'LR':>9s}{'OpenCLIP, cosine':>20s}{'vMF-CLIP, PPK':>18s}")
    for setting, batch, lr, tag in TABLE:
        oc, vm = r10(f"openclip_{tag}", "cosine"), r10(f"vmf_clip_{tag}", "ppk")
        print(f"{setting:34s}{batch:>6s}{lr:>9s}{oc[0]:>13.3f} / {oc[1]:.3f}{vm[0]:>11.3f} / {vm[1]:.3f}")
    print("(all models / both scores in", RETRIEVAL, ")")
    for name, (_, run) in RUNS.items():
        losses = epoch_losses(run)
        if losses:
            print(f"  mean training loss per epoch, {run}: "
                  + " ".join(f"{v:.2f}" for v in losses) + f"   (ln 1024 = {np.log(1024):.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute the retrieval CSV (encodings stay cached)")
    args = ap.parse_args()
    if cr.need_compute([RETRIEVAL], args.force):
        compute()
    report()


if __name__ == "__main__":
    main()
