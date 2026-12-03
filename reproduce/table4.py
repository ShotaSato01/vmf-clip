#!/usr/bin/env python3
"""Table 4: modality-wise concentration decomposition.

Per-dataset verification AUROC (3-seed means) of query kappa, candidate kappa,
coupled pair eta, and the shuffled-kappa control, for top-1 selected by PPK and
by cosine, under the paper's train-calib calibration. Reads
outputs/train_calib/train_calib_confidence_per_seed.csv from reproduce/prepare.py.

Usage (repo root): python reproduce/table4.py
"""
from __future__ import annotations

from common import DATASETS, TRAIN_CALIB_DIR, per_dataset_mean_sd, read_csv

SIGNALS = (
    ("query kappa_q", "query_kappa"),
    ("cand. kappa_c", "cand_kappa"),
    ("pair eta", "pair_eta_angle"),
    ("shuf. kappa (control)", "shuf_both_pair_eta"),
)
DATASET_LABELS = {"coco": "COCO", "flickr": "F30k", "wit": "WIT"}


def main() -> None:
    rows = read_csv(TRAIN_CALIB_DIR / "train_calib_confidence_per_seed.csv")

    header = f"{'Signal':<24}" + "".join(
        f"{DATASET_LABELS[d] + ' ' + direction.upper():<12}"
        for direction in ("i2t", "t2i") for d in DATASETS)
    for retriever, title in (("ppk", "Top-1 selected by PPK"), ("cosine", "Top-1 selected by cosine")):
        print(f"-- {title}")
        print(header)
        for label, signal in SIGNALS:
            cells = []
            for direction in ("i2t", "t2i"):
                for dataset in DATASETS:
                    mean, _ = per_dataset_mean_sd(
                        rows, "AUROC", dataset,
                        encoder="vmf_clip", retriever=retriever, signal=signal,
                        direction=direction, calib_source="train")
                    cells.append(f"{mean:.3f}")
            print(f"{label:<24}" + "".join(f"{c:<12}" for c in cells))
        print()


if __name__ == "__main__":
    main()
