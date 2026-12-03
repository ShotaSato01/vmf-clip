#!/usr/bin/env python3
"""Appendix H (Table tab:app_prob_baselines): probabilistic baselines under our protocol.

Formats the table from the per-seed result files of the three baselines (see baselines/README.md for how
to train and evaluate them):

  ProLIP   baselines/prolip/eval_prolip.py --epoch 30
             -> prolip/prolip_{retrieval,confidence}_ep30.csv           (rule "cosine")
  PCME++   baselines/pcmepp/eval_pcmepp.py
             -> pcmepp/pcmepp_{retrieval,confidence}_ep30.csv           (rules "csd" and "cosine")
           baselines/pcmepp/openclip_continue.py (budget control, CLIP loss)
             -> pcmepp/openclip_continue/seed{S}/eval.json
  ProbVLM  baselines/probvlm/train_eval_probvlm_stable.py --steps 60000 --variants stable_nll1_cross1e-4
             -> probvlm/stable_auroc_seed{S}_steps60000.csv
           (a post-hoc adapter: its retrieval is OpenCLIP cosine, so its R@10 cells repeat the OpenCLIP row)

all under $VMF_CLIP_PROB_BASELINES_DIR (default outputs/prob_baselines). The OpenCLIP (cosine, entropy)
and vMF-CLIP (PPK, PPK entropy) reference rows repeat Tables 1/3 and are read from the outputs of
reproduce/prepare.py; they are skipped with a note if those outputs are missing.

Every cell: 3-dataset (COCO / Flickr30k / WIT-EN) macro average within each seed, then mean +/- sd over
seeds 0/1/2. Verification AUROC is on each model's own top-1 pairs; sigma / uncertainty scores are
sign-flipped so that higher means more confident.

Usage (repo root): python reproduce/appendix_h_prob_baselines.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from common import ANGLE_DIR, DATASETS, ROOT, SEEDS, TRAIN_CALIB_DIR, fmt, macro_mean_sd, read_csv

RESULTS = Path(os.environ.get("VMF_CLIP_PROB_BASELINES_DIR", ROOT / "outputs" / "prob_baselines"))
DIRS = ("i2t", "t2i")


def need(path: Path, how: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — {how}")
    return path


def as_str(rows):
    return [{k: str(v) for k, v in r.items()} for r in rows]


def main() -> None:
    prolip_r = read_csv(need(RESULTS / "prolip" / "prolip_retrieval_ep30.csv", "run baselines/prolip/eval_prolip.py"))
    prolip_c = read_csv(RESULTS / "prolip" / "prolip_confidence_ep30.csv")
    pcme_r = read_csv(need(RESULTS / "pcmepp" / "pcmepp_retrieval_ep30.csv", "run baselines/pcmepp/eval_pcmepp.py"))
    pcme_c = read_csv(RESULTS / "pcmepp" / "pcmepp_confidence_ep30.csv")
    control = []
    for seed in SEEDS:
        path = need(RESULTS / "pcmepp" / "openclip_continue" / f"seed{seed}" / "eval.json",
                    "run baselines/pcmepp/openclip_continue.py")
        control += as_str(json.loads(path.read_text()))
    probvlm = []
    for seed in SEEDS:
        probvlm += read_csv(need(RESULTS / "probvlm" / f"stable_auroc_seed{seed}_steps60000.csv",
                                 "run baselines/probvlm/train_eval_probvlm_stable.py --steps 60000"))
    probvlm = [r for r in probvlm if r["variant"] == "stable_nll1_cross1e-4"]

    def cell(rows, key, **flt):
        return fmt(*macro_mean_sd(rows, key, **flt))

    def r10(rows, **flt):
        return [cell(rows, "R@10", direction=d, **flt) for d in DIRS]

    def auc(rows, key="auroc", **flt):
        return [cell(rows, key, direction=d, **flt) for d in DIRS]

    blank = ["", ""]
    table: list[tuple[str, str, list[str], list[str]] | None] = []

    # reference rows (Tables 1 / 2), from reproduce/prepare.py outputs
    try:
        angle_r = read_csv(ANGLE_DIR / "retrieval_per_seed.csv")
        angle_c = read_csv(ANGLE_DIR / "confidence_per_seed.csv")
        openclip_r10 = r10(angle_r, encoder="openclip", retriever="cosine")
        table.append(("OpenCLIP (cosine)", "entropy", openclip_r10,
                      auc(angle_c, "AUROC", encoder="openclip", retriever="cosine", signal="negative_softmax_entropy")))
    except FileNotFoundError as err:
        print(f"[note] OpenCLIP reference row skipped: {err}")
        openclip_r10 = None
    table.append(("  + same fine-tuning, CLIP loss", "--", r10(control), ["--", "--"]))
    try:
        extras = read_csv(TRAIN_CALIB_DIR / "table1_extras_per_seed.csv")
        train_conf = read_csv(TRAIN_CALIB_DIR / "train_calib_confidence_per_seed.csv")
        table.append(("vMF-CLIP (PPK)", "PPK entropy",
                      r10(extras, encoder="vmf_clip", variant="PPK", calib_source="train"),
                      auc(train_conf, "AUROC", encoder="vmf_clip", retriever="ppk",
                          signal="negative_softmax_entropy", calib_source="train")))
    except FileNotFoundError as err:
        print(f"[note] vMF-CLIP reference row skipped: {err}")
    table.append(None)

    table += [
        ("ProLIP (cosine)", "query sigma", r10(prolip_r, rule="cosine"),
         auc(prolip_c, rule="cosine", signal="prolip_query_unc")),
        ("", "pair sigma", blank, auc(prolip_c, rule="cosine", signal="prolip_pair_unc")),
        ("", "entropy", blank, auc(prolip_c, rule="cosine", signal="neg_entropy")),
        ("", "margin", blank, auc(prolip_c, rule="cosine", signal="margin")),
        ("", "top-1 score", blank, auc(prolip_c, rule="cosine", signal="top1_score")),
        None,
        ("PCME++ (CSD)", "query sigma", r10(pcme_r, rule="csd"), auc(pcme_c, rule="csd", signal="pcmepp_query_unc")),
        ("", "pair sigma", blank, auc(pcme_c, rule="csd", signal="pcmepp_pair_unc")),
        ("", "margin", blank, auc(pcme_c, rule="csd", signal="margin")),
        ("", "top-1 score", blank, auc(pcme_c, rule="csd", signal="top1_score")),
        ("PCME++ (cosine)", "pair sigma", r10(pcme_r, rule="cosine"),
         auc(pcme_c, rule="cosine", signal="pcmepp_pair_unc")),
        None,
        ("ProbVLM, stabilized", "pair aleatoric", openclip_r10 or ["(= OpenCLIP cosine)", ""],
         auc(probvlm, signal="pair_aleatoric")),
        ("(on OpenCLIP)", "query aleatoric", blank, auc(probvlm, signal="query_aleatoric")),
        ("", "pair epistemic", blank, auc(probvlm, signal="pair_epistemic")),
    ]

    head = f"{'Model':<32} {'Signal':<16} {'R@10 I2T':<13} {'R@10 T2I':<13} {'AUROC I2T':<13} {'AUROC T2I':<13}"
    print("Appendix H: probabilistic baselines (3-dataset macro average, mean±sd over seeds "
          f"{', '.join(SEEDS)}; datasets {', '.join(DATASETS)})")
    print(head)
    print("-" * len(head))
    for row in table:
        if row is None:
            print("-" * len(head))
            continue
        model, signal, (ri, rt), (ai, at) = row
        print(f"{model:<32} {signal:<16} {ri:<13} {rt:<13} {ai:<13} {at:<13}")


if __name__ == "__main__":
    main()
