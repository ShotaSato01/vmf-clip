#!/usr/bin/env python3
"""Appendix E (Tables Ap.4-Ap.7): per-dataset breakdowns.

Prints the per-dataset retrieval tables (R@1 / R@5 / R@10) and the per-dataset
verification-AUROC table, assembled from the outputs of reproduce/prepare.py:
  cosine / constant-kappa retrieval  <- outputs/table2_confidence_angle/retrieval_per_seed.csv
  PPK / shuffled-kappa retrieval     <- outputs/train_calib/table1_extras_per_seed.csv (train-calib)
  calibration-free AUROC rows               <- outputs/table2_confidence_angle/confidence_per_seed.csv
  MC Dropout / adversarial rows      <- outputs/table2_confidence/confidence_per_seed.csv
  calibration-dependent AUROC rows          <- outputs/train_calib/train_calib_confidence_per_seed.csv

Usage (repo root): python reproduce/appendix_e.py
"""
from __future__ import annotations

from common import ANGLE_DIR, DATASETS, MCD_DIR, TRAIN_CALIB_DIR, fmt, per_dataset_mean_sd, read_csv

DATASET_LABELS = {"coco": "COCO", "flickr": "Flickr30k", "wit": "WIT-EN"}


def retrieval_tables() -> None:
    retrieval = read_csv(ANGLE_DIR / "retrieval_per_seed.csv")
    extras = read_csv(TRAIN_CALIB_DIR / "table1_extras_per_seed.csv")

    def cosine(encoder, dataset, direction, metric):
        return fmt(*per_dataset_mean_sd(retrieval, metric, dataset,
                                        encoder=encoder, retriever="cosine", direction=direction), digits=4)

    def extra(encoder, variant, dataset, direction, metric):
        return fmt(*per_dataset_mean_sd(extras, metric, dataset,
                                        encoder=encoder, variant=variant, calib_source="train",
                                        direction=direction), digits=4)

    rows = [
        ("OpenCLIP  Cosine", lambda ds, d, m: cosine("openclip", ds, d, m)),
        ("OpenCLIP  PPK", lambda ds, d, m: extra("openclip", "PPK", ds, d, m)),
        ("vMF-CLIP  Cosine", lambda ds, d, m: cosine("vmf_clip", ds, d, m)),
        ("vMF-CLIP  PPK", lambda ds, d, m: extra("vmf_clip", "PPK", ds, d, m)),
        ("vMF-CLIP  +shuf. kappa", lambda ds, d, m: extra("vmf_clip", "PPK-shuffled-kappa", ds, d, m)),
        ("vMF-CLIP  +const. kappa", lambda ds, d, m: cosine("vmf_clip", ds, d, m)),
    ]
    for metric in ("R@1", "R@5", "R@10"):
        print(f"== Per-dataset {metric} ==")
        print(f"{'Encoder / Score':<26}" + "".join(
            f"{DATASET_LABELS[ds] + ' ' + d.upper():<18}" for ds in DATASETS for d in ("i2t", "t2i")))
        for label, cell in rows:
            print(f"{label:<26}" + "".join(f"{cell(ds, d, metric):<18}" for ds in DATASETS for d in ("i2t", "t2i")))
        print()


def auroc_table() -> None:
    angle = read_csv(ANGLE_DIR / "confidence_per_seed.csv")
    mcd = read_csv(MCD_DIR / "confidence_per_seed.csv")
    train_calib = read_csv(TRAIN_CALIB_DIR / "train_calib_confidence_per_seed.csv")

    def free(encoder, retriever, signal, dataset, direction):
        return fmt(*per_dataset_mean_sd(angle, "AUROC", dataset, encoder=encoder,
                                        retriever=retriever, signal=signal, direction=direction))

    def dedicated(signal, dataset, direction):
        return fmt(*per_dataset_mean_sd(mcd, "AUROC", dataset, encoder="openclip",
                                        retriever="cosine", signal=signal, direction=direction))

    def train(encoder, retriever, signal, dataset, direction):
        return fmt(*per_dataset_mean_sd(train_calib, "AUROC", dataset, encoder=encoder,
                                        retriever=retriever, signal=signal, direction=direction,
                                        calib_source="train"))

    blocks = [
        ("OpenCLIP: cosine retrieval", [
            ("Cosine margin", lambda ds, d: free("openclip", "cosine", "cosine_margin", ds, d)),
            ("Entropy", lambda ds, d: free("openclip", "cosine", "negative_softmax_entropy", ds, d)),
            ("Pair eta", lambda ds, d: train("openclip", "cosine", "pair_eta_angle", ds, d)),
        ]),
        ("vMF-CLIP: cosine retrieval", [
            ("Cosine margin", lambda ds, d: free("vmf_clip", "cosine", "cosine_margin", ds, d)),
            ("Entropy", lambda ds, d: free("vmf_clip", "cosine", "negative_softmax_entropy", ds, d)),
            ("Pair eta", lambda ds, d: train("vmf_clip", "cosine", "pair_eta_angle", ds, d)),
        ]),
        ("vMF-CLIP: native PPK retrieval", [
            ("PPK margin", lambda ds, d: train("vmf_clip", "ppk", "ppk_margin", ds, d)),
            ("PPK entropy", lambda ds, d: train("vmf_clip", "ppk", "negative_softmax_entropy", ds, d)),
            ("Pair eta", lambda ds, d: train("vmf_clip", "ppk", "pair_eta_angle", ds, d)),
        ]),
        ("OpenCLIP: dedicated uncertainty estimators", [
            ("Top-1 similarity", lambda ds, d: free("openclip", "cosine", "top1_cosine", ds, d)),
            ("MC Dropout (50 passes)", lambda ds, d: dedicated("mcd_top1_consistency", ds, d)),
            ("Adv. stability (score grad.)", lambda ds, d: dedicated("adversarial_linear", ds, d)),
        ]),
    ]
    print("== Per-dataset top-1 match-verification AUROC ==")
    print(f"{'Signal':<30}" + "".join(
        f"{DATASET_LABELS[ds] + ' ' + d.upper():<16}" for ds in DATASETS for d in ("i2t", "t2i")))
    for title, rows in blocks:
        print(f"-- {title}")
        for label, cell in rows:
            print(f"{label:<30}" + "".join(f"{cell(ds, d):<16}" for ds in DATASETS for d in ("i2t", "t2i")))


def main() -> None:
    retrieval_tables()
    auroc_table()


if __name__ == "__main__":
    main()
