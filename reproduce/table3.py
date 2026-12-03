#!/usr/bin/env python3
"""Table 3: top-1 match-verification AUROC (3-dataset macro average, three seeds).

Assembles the four blocks from the outputs of reproduce/prepare.py:
  calibration-free signals (cosine margin, entropy, top-1 similarity)
      <- outputs/table2_confidence_angle/confidence_per_seed.csv
  MC Dropout / adversarial stability
      <- outputs/table2_confidence/confidence_per_seed.csv
  calibration-dependent signals under the paper's train-calib calibration
  (pair eta everywhere; PPK margin and PPK entropy)
      <- outputs/train_calib/train_calib_confidence_per_seed.csv

Usage (repo root): python reproduce/table3.py
"""
from __future__ import annotations

from common import ANGLE_DIR, MCD_DIR, TRAIN_CALIB_DIR, fmt, macro_mean_sd, read_csv


def main() -> None:
    angle = read_csv(ANGLE_DIR / "confidence_per_seed.csv")
    mcd = read_csv(MCD_DIR / "confidence_per_seed.csv")
    train_calib = read_csv(TRAIN_CALIB_DIR / "train_calib_confidence_per_seed.csv")

    def free(encoder, retriever, signal, direction):
        return fmt(*macro_mean_sd(angle, "AUROC", encoder=encoder, retriever=retriever,
                                  signal=signal, direction=direction))

    def dedicated(signal, direction):
        return fmt(*macro_mean_sd(mcd, "AUROC", encoder="openclip", retriever="cosine",
                                  signal=signal, direction=direction))

    def train(encoder, retriever, signal, direction):
        return fmt(*macro_mean_sd(train_calib, "AUROC", encoder=encoder, retriever=retriever,
                                  signal=signal, direction=direction, calib_source="train"))

    blocks = [
        ("OpenCLIP: cosine retrieval", [
            ("Cosine margin", lambda d: free("openclip", "cosine", "cosine_margin", d)),
            ("Entropy", lambda d: free("openclip", "cosine", "negative_softmax_entropy", d)),
            ("Pair eta", lambda d: train("openclip", "cosine", "pair_eta_angle", d)),
        ]),
        ("vMF-CLIP: cosine retrieval", [
            ("Cosine margin", lambda d: free("vmf_clip", "cosine", "cosine_margin", d)),
            ("Entropy", lambda d: free("vmf_clip", "cosine", "negative_softmax_entropy", d)),
            ("Pair eta", lambda d: train("vmf_clip", "cosine", "pair_eta_angle", d)),
        ]),
        ("vMF-CLIP: native PPK retrieval", [
            ("PPK margin", lambda d: train("vmf_clip", "ppk", "ppk_margin", d)),
            ("PPK entropy", lambda d: train("vmf_clip", "ppk", "negative_softmax_entropy", d)),
            ("Pair eta", lambda d: train("vmf_clip", "ppk", "pair_eta_angle", d)),
        ]),
        ("OpenCLIP: dedicated uncertainty estimators", [
            ("Top-1 similarity", lambda d: free("openclip", "cosine", "top1_cosine", d)),
            ("MC Dropout (50 passes)", lambda d: dedicated("mcd_top1_consistency", d)),
            ("Adv. stability (score grad.)", lambda d: dedicated("adversarial_linear", d)),
        ]),
    ]

    print(f"{'Signal':<30} {'I2T':<14} {'T2I':<14}")
    for title, rows in blocks:
        print(f"-- {title}")
        for label, value in rows:
            print(f"{label:<30} {value('i2t'):<14} {value('t2i'):<14}")


if __name__ == "__main__":
    main()
