#!/usr/bin/env python3
"""Table 1: cosine-retrieval preservation and concentration controls.

Assembles the six R@10 rows (3-dataset macro average, mean +/- sd over three
seeds) from the outputs of reproduce/prepare.py:
  cosine and constant-kappa rows  <- outputs/table2_confidence_angle/retrieval_per_seed.csv
  PPK and shuffled-kappa rows     <- outputs/train_calib/table1_extras_per_seed.csv
                                      (train-calib calibration, the paper's convention)

Usage (repo root): python reproduce/table1.py
"""
from __future__ import annotations

from common import TRAIN_CALIB_DIR, ANGLE_DIR, fmt, macro_mean_sd, read_csv


def main() -> None:
    retrieval = read_csv(ANGLE_DIR / "retrieval_per_seed.csv")
    extras = read_csv(TRAIN_CALIB_DIR / "table1_extras_per_seed.csv")

    def cosine_row(encoder: str, direction: str) -> str:
        return fmt(*macro_mean_sd(retrieval, "R@10", encoder=encoder, retriever="cosine", direction=direction))

    def extras_row(encoder: str, variant: str, direction: str) -> str:
        return fmt(*macro_mean_sd(extras, "R@10", encoder=encoder, variant=variant,
                                  calib_source="train", direction=direction))

    rows = [
        ("OpenCLIP", "Cosine", cosine_row("openclip", "i2t"), cosine_row("openclip", "t2i")),
        ("OpenCLIP", "PPK", extras_row("openclip", "PPK", "i2t"), extras_row("openclip", "PPK", "t2i")),
        ("vMF-CLIP", "Cosine", cosine_row("vmf_clip", "i2t"), cosine_row("vmf_clip", "t2i")),
        ("vMF-CLIP", "PPK", extras_row("vmf_clip", "PPK", "i2t"), extras_row("vmf_clip", "PPK", "t2i")),
        ("vMF-CLIP", "+shuf. kappa",
         extras_row("vmf_clip", "PPK-shuffled-kappa", "i2t"), extras_row("vmf_clip", "PPK-shuffled-kappa", "t2i")),
        # constant-kappa PPK ranks identically to cosine
        ("vMF-CLIP", "+const. kappa", cosine_row("vmf_clip", "i2t"), cosine_row("vmf_clip", "t2i")),
    ]

    print(f"{'Encoder':<10} {'Score':<15} {'I2T R@10':<14} {'T2I R@10':<14}")
    for encoder, score, i2t, t2i in rows:
        print(f"{encoder:<10} {score:<15} {i2t:<14} {t2i:<14}")


if __name__ == "__main__":
    main()
