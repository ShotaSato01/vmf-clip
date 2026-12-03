#!/usr/bin/env python3
"""Held-out CC3M validation pairs for the camera-ready training-dynamics / large-batch analyses.

Used by reproduce/appendix_f_dynamics.py (12,000 pairs, in-batch accuracy per epoch) and
reproduce/appendix_c_batch1024.py (CC3M reference norms of the batch-1024 checkpoints).

The pair set is defined by the loader, not by an explicit index list: the 16 validation shards
are split over `workers` DataLoader workers (worker w reads shards w, w+workers, ...; pairs in
sorted key order within a shard) and batches of `batch` pairs are taken round-robin over the
workers until `n` pairs are collected. With the defaults (12 workers, batch 500, n = 12,000) this
is the first 1,000 pairs of shards 0-11, which is the sample set behind the paper's numbers;
changing `workers` or `batch` changes the sample.
"""
from __future__ import annotations

import glob
import io
import os
import tarfile
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[1]
N_PAIRS, BATCH, WORKERS = 12000, 500, 12


def validation_shards() -> list[str]:
    data_root = Path(os.environ.get("VMF_CLIP_DATA_ROOT", ROOT / "data"))
    tars = sorted(glob.glob(str(data_root / "cc3m" / "cc3m-validation-*.tar")))
    if not tars:
        raise FileNotFoundError(f"no CC3M validation shards under {data_root / 'cc3m'}")
    return tars


class TarPairs(IterableDataset):
    """(preprocessed image, caption) pairs from WebDataset tar shards, sharded over workers."""

    def __init__(self, tars, preprocess):
        self.tars, self.preprocess = tars, preprocess

    def __iter__(self):
        info = get_worker_info()
        tars = self.tars if info is None else self.tars[info.id::info.num_workers]
        for tpath in tars:
            with tarfile.open(tpath) as tf:
                members = {m.name: m for m in tf.getmembers()}
                for stem in sorted({Path(k).stem for k in members if k.endswith(".jpg")}):
                    jm, tm = members.get(stem + ".jpg"), members.get(stem + ".txt")
                    if jm is None or tm is None:
                        continue
                    try:
                        img = Image.open(io.BytesIO(tf.extractfile(jm).read())).convert("RGB")
                        cap = tf.extractfile(tm).read().decode("utf-8").strip()
                    except Exception:
                        continue
                    if cap:
                        yield self.preprocess(img), cap


def _collate(batch):
    return torch.stack([x[0] for x in batch]), [x[1] for x in batch]


@torch.no_grad()
def encode_cc3m_val(model, tokenizer, preprocess, device, *, n=N_PAIRS, batch=BATCH, workers=WORKERS,
                    autocast=True):
    """Raw (pre-normalization) image / text features of the first `n` loader pairs: ([n,D], [n,D])."""
    loader = DataLoader(TarPairs(validation_shards(), preprocess), batch_size=batch, num_workers=workers,
                        collate_fn=_collate)
    zi, zt, k = [], [], 0
    for images, caps in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=autocast and device.type == "cuda"):
            zi.append(model.encode_image(images.to(device), normalize=False).float())
            zt.append(model.encode_text(tokenizer(caps).to(device), normalize=False).float())
        k += images.shape[0]
        if k >= n:
            break
    return torch.cat(zi)[:n], torch.cat(zt)[:n]
