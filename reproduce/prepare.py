#!/usr/bin/env python3
"""Shared preparation for the reproduce/ scripts (run once after training).

Steps (each skipped when its output already exists; --force redoes all):
  1. CC3M reference-norm anchors (train-calib calibration)
       -> results/calibration/cc3m_norms_{openclip,vmf}_seed{N}.json
  2. Beta-free benchmark at the realized angle; also builds the shared
     embedding cache and the cosine/PPK retrieval CSVs
       -> outputs/table2_confidence_angle/, outputs/table2_confidence/embedding_cache/
  3. MC Dropout (50 passes) + linearized adversarial stability
       -> outputs/table2_confidence/
  4. Train-beta recompute of every calibration-dependent quantity (Tables 1-3, chain)
       -> outputs/train_calib/train_calib_{confidence,retrieval,chain}_per_seed.csv
  5. PPK / shuffled-kappa retrieval rows of Table 1
       -> outputs/train_calib/table1_extras_per_seed.csv

Checkpoints are read from logs/ under the default run names (override with
VMF_CLIP_SEED_CKPT / VMF_CLIP_OPENCLIP_SEED_CKPT, templates with {seed}).

Usage (repo root): python reproduce/prepare.py [--force]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "lib"
CALIB = ROOT / "results" / "calibration"
ANGLE_DIR = ROOT / "outputs" / "table2_confidence_angle"
MCD_DIR = ROOT / "outputs" / "table2_confidence"
CACHE = Path(os.environ.get("VMF_CLIP_CACHE_DIR", MCD_DIR / "embedding_cache"))
DATA_ROOT = Path(os.environ.get("VMF_CLIP_DATA_ROOT", ROOT / "data"))
TRAIN_CALIB_DIR = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "train_calib"))

VMF_CKPT = os.environ.get(
    "VMF_CLIP_SEED_CKPT",
    str(ROOT / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}" / "checkpoints" / "epoch_30.pt"))
OPENCLIP_CKPT = os.environ.get(
    "VMF_CLIP_OPENCLIP_SEED_CKPT",
    str(ROOT / "logs" / "openclip_vit_b32_cc3m_baseline_seed{seed}" / "checkpoints" / "epoch_30.pt"))


def run(script: Path, *args: str) -> None:
    print(f"\n=== running {script.relative_to(ROOT)} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(script), *args], check=True, cwd=ROOT)


def ckpt_args() -> list[str]:
    out: list[str] = []
    for seed in (0, 1, 2):
        out += ["--openclip-model-path", OPENCLIP_CKPT.format(seed=seed)]
    for seed in (0, 1, 2):
        out += ["--vmf-model-path", VMF_CKPT.format(seed=seed)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="redo every step even if outputs exist")
    args = parser.parse_args()

    # 1. calibration anchors
    for encoder in ("openclip", "vmf"):
        anchors = [CALIB / f"cc3m_norms_{encoder}_seed{s}.json" for s in (0, 1, 2)]
        if args.force or not all(a.exists() for a in anchors):
            run(EVAL / "train_calib" / "cc3m_reference_norms.py", "--encoder", encoder)
        else:
            print(f"[skip] calibration anchors ({encoder}) exist")

    # 2. calibration-free benchmark + embedding cache + retrieval CSVs
    if args.force or not (ANGLE_DIR / "confidence_per_seed.csv").exists():
        run(EVAL / "table2_confidence_benchmark_angle.py", *ckpt_args(),
            "--data", "coco,flickr,wit", "--skip-mcd", "--skip-ensemble", "--adversarial", "none",
            "--data-root", str(DATA_ROOT),
            "--cache-dir", str(CACHE), "--output-dir", str(ANGLE_DIR))
    else:
        print("[skip] calibration-free benchmark exists")

    # 3. MC Dropout + adversarial stability
    if args.force or not (MCD_DIR / "confidence_per_seed.csv").exists():
        run(EVAL / "table2_confidence_benchmark.py", *ckpt_args(),
            "--data", "coco,flickr,wit", "--mcd-passes", "50", "--skip-ensemble",
            "--adversarial", "linear",
            "--data-root", str(DATA_ROOT),
            "--cache-dir", str(CACHE), "--output-dir", str(MCD_DIR))
    else:
        print("[skip] MC Dropout / adversarial benchmark exists")

    # 4. train-calib recompute (Tables 1-3 + chain summaries)
    if args.force or not (TRAIN_CALIB_DIR / "train_calib_confidence_per_seed.csv").exists():
        run(EVAL / "train_calib" / "recompute_train_calib_from_cache.py")
    else:
        print("[skip] train-calib recompute exists")

    # 5. PPK / shuffled-kappa retrieval rows
    if args.force or not (TRAIN_CALIB_DIR / "table1_extras_per_seed.csv").exists():
        run(EVAL / "train_calib" / "table1_train_calib_extras.py")
    else:
        print("[skip] table1 extras exist")

    print("\nprepare done — the reproduce/ table and figure scripts are ready to run.")


if __name__ == "__main__":
    main()
