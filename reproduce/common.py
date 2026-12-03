#!/usr/bin/env python3
"""Shared loaders/aggregators for the reproduce/ table formatters.

The formatters read three result files produced by reproduce/prepare.py:
  outputs/table2_confidence_angle/{retrieval,confidence}_per_seed.csv   (calibration-free)
  outputs/table2_confidence/confidence_per_seed.csv                     (MC Dropout / adversarial)
  outputs/train_calib/train_calib_confidence_per_seed.csv                   (calibration-dependent, train-calib)
  outputs/train_calib/table1_extras_per_seed.csv                          (PPK / shuffled-kappa retrieval)
"""
from __future__ import annotations

import csv
import os
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANGLE_DIR = ROOT / "outputs" / "table2_confidence_angle"
MCD_DIR = ROOT / "outputs" / "table2_confidence"
TRAIN_CALIB_DIR = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", ROOT / "outputs" / "train_calib"))

DATASETS = ("coco", "flickr", "wit")
SEEDS = ("0", "1", "2")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run reproduce/prepare.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def macro_mean_sd(rows: list[dict[str, str]], value_key: str, **filters: str) -> tuple[float, float]:
    """3-dataset macro average within each seed, then mean +/- sd over seeds."""
    seed_means = []
    for seed in SEEDS:
        vals = [float(r[value_key]) for r in rows
                if r["seed"] == seed and all(r[k] == v for k, v in filters.items())]
        if len(vals) != len(DATASETS):
            raise ValueError(f"expected {len(DATASETS)} values for seed {seed}, {filters}; got {len(vals)}")
        seed_means.append(sum(vals) / len(vals))
    return st.mean(seed_means), st.stdev(seed_means)


def per_dataset_mean_sd(rows: list[dict[str, str]], value_key: str, dataset: str,
                        **filters: str) -> tuple[float, float]:
    vals = [float(r[value_key]) for r in rows
            if r["dataset"] == dataset and all(r[k] == v for k, v in filters.items())]
    if len(vals) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} values for {dataset}, {filters}; got {len(vals)}")
    return st.mean(vals), st.stdev(vals)


def fmt(mean: float, sd: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f}±{sd:.{digits}f}"
