#!/usr/bin/env python3
"""Zero-shot classification benchmarks for reproduce/appendix_c_zeroshot.py.

Five torchvision datasets (test splits; EuroSAT has no official split and is used in full),
one dataset-specific prompt template each. Data are read from (and, if missing, downloaded by
torchvision into) $VMF_CLIP_DATA_ROOT (default <repo>/data): cifar-10-batches-py/,
cifar-100-python/, stl10_binary/, food-101/, eurosat/2750/.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name -> (torchvision class, split, prompt template)
SPECS = {
    "cifar10": ("CIFAR10", "test", "a photo of a {}."),
    "cifar100": ("CIFAR100", "test", "a photo of a {}."),
    "stl10": ("STL10", "test", "a photo of a {}."),
    "food101": ("Food101", "test", "a photo of {}, a type of food."),
    "eurosat": ("EuroSAT", "all", "a satellite photo of {}."),
}
DATASETS = tuple(SPECS)


def clean_classname(name: str) -> str:
    return name.replace("_", " ").replace("/", " ").strip()


def load(name: str):
    """Return (examples [(PIL image | path, label)], classnames, template)."""
    import torchvision.datasets as tvds

    tv_name, split, template = SPECS[name]
    root = str(Path(os.environ.get("VMF_CLIP_DATA_ROOT", ROOT / "data")))
    cls = getattr(tvds, tv_name)
    if tv_name in ("CIFAR10", "CIFAR100"):
        ds = cls(root=root, train=False, download=True)
    elif tv_name == "EuroSAT":
        ds = cls(root=root, download=True)
    else:
        ds = cls(root=root, split=split, download=True)
    if tv_name == "EuroSAT":
        examples = [(path, label) for path, label in ds.samples]
    else:
        examples = [ds[i] for i in range(len(ds))]
    return examples, [clean_classname(str(c)) for c in ds.classes], template
