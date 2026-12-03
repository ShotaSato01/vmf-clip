#!/usr/bin/env python3
"""Shared helpers for vmf_clip evaluation scripts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

import retrieval_base as base
import norm_analysis as vmf_clip_norm


REPO_ROOT = vmf_clip_norm.REPO_ROOT
OPENCLIP_SRC = vmf_clip_norm.OPENCLIP_SRC
VMF_CLIP_SRC = REPO_ROOT / "vMF_CLIP" / "src"
DEFAULT_EMBED_CACHE_DIR = REPO_ROOT / "outputs" / ".embedding_cache"

resolve_checkpoint_path = vmf_clip_norm.resolve_checkpoint_path
load_model = vmf_clip_norm.load_model
encode_images_with_norm_fallback = vmf_clip_norm.encode_images_with_norm_fallback
encode_texts_with_norm_fallback = vmf_clip_norm.encode_texts_with_norm_fallback
find_model_run_name = vmf_clip_norm.find_model_run_name


def compute_embed_cache_key(
    model_path: Path, data_arg: str, split: str, need_kappa: bool, max_samples: int | None = None
) -> str:
    raw = f"{model_path.resolve()}|{data_arg}|{split}|{need_kappa}|{max_samples}"
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def load_or_encode_images(
    cache_dir: Path | None,
    cache_key: str,
    model: torch.nn.Module,
    records: list[Any],
    preprocess: Any,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    need_kappa: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if cache_dir is not None:
        cache_path = cache_dir / f"img_{cache_key}.npz"
        if cache_path.exists():
            data = np.load(str(cache_path))
            mu = torch.from_numpy(data["mu"])
            kappa = torch.from_numpy(data["kappa"]) if ("kappa" in data and need_kappa) else None
            norm = torch.from_numpy(data["norm"])
            print(f"[embed-cache] loaded image embeddings from {cache_path.name}")
            return mu, kappa, norm

    mu, kappa, norm = encode_images_with_norm_fallback(
        model, records, preprocess, batch_size, num_workers, device, need_kappa
    )

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, Any] = {"mu": mu.numpy(), "norm": norm.numpy()}
        if kappa is not None:
            save_dict["kappa"] = kappa.numpy()
        np.savez(str(cache_path), **save_dict)
        print(f"[embed-cache] saved image embeddings to {cache_path.name}")

    return mu, kappa, norm


def load_or_encode_texts(
    cache_dir: Path | None,
    cache_key: str,
    model: torch.nn.Module,
    tokenizer: Any,
    captions: list[str],
    batch_size: int,
    device: torch.device,
    need_kappa: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    if cache_dir is not None:
        cache_path = cache_dir / f"txt_{cache_key}.npz"
        if cache_path.exists():
            data = np.load(str(cache_path))
            mu = torch.from_numpy(data["mu"])
            kappa = torch.from_numpy(data["kappa"]) if ("kappa" in data and need_kappa) else None
            norm = torch.from_numpy(data["norm"])
            print(f"[embed-cache] loaded text embeddings from {cache_path.name}")
            return mu, kappa, norm

    mu, kappa, norm = encode_texts_with_norm_fallback(
        model, tokenizer, captions, batch_size, device, need_kappa
    )

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        save_dict: dict[str, Any] = {"mu": mu.numpy(), "norm": norm.numpy()}
        if kappa is not None:
            save_dict["kappa"] = kappa.numpy()
        np.savez(str(cache_path), **save_dict)
        print(f"[embed-cache] saved text embeddings to {cache_path.name}")

    return mu, kappa, norm


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def find_run_dir(model_path: str | Path) -> Path:
    path = Path(model_path)
    if path.is_file() and path.parent.name == "checkpoints":
        return path.parent.parent
    if path.is_dir() and (path / "checkpoints").is_dir():
        return path
    return path.parent


def load_run_params(model_path: str | Path) -> dict[str, str]:
    run_dir = find_run_dir(model_path)
    params_path = run_dir / "params.txt"
    if not params_path.is_file():
        return {}

    params: dict[str, str] = {}
    with params_path.open("r", encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            params[key.strip()] = value.strip()
    return params


def infer_vmf_clip_target_confidences(
    model_path: str | Path,
    metadata: dict[str, Any],
    cli_shared: float | None = None,
    cli_image: float | None = None,
    cli_text: float | None = None,
) -> tuple[float | None, float | None]:
    params = load_run_params(model_path)
    metadata_shared = _coerce_float(metadata.get("target_confidence"))
    params_shared = _coerce_float(params.get("target_confidence"))
    shared = cli_shared if cli_shared is not None else metadata_shared
    if shared is None:
        shared = params_shared
    if shared is None:
        shared = base.infer_target_confidence(Path(model_path), metadata, None)

    image_target_confidence = cli_image
    if image_target_confidence is None:
        image_target_confidence = _coerce_float(metadata.get("image_target_confidence"))
    if image_target_confidence is None:
        image_target_confidence = _coerce_float(params.get("image_target_confidence"))
    if image_target_confidence is None:
        image_target_confidence = shared

    text_target_confidence = cli_text
    if text_target_confidence is None:
        text_target_confidence = _coerce_float(metadata.get("text_target_confidence"))
    if text_target_confidence is None:
        text_target_confidence = _coerce_float(params.get("text_target_confidence"))
    if text_target_confidence is None:
        text_target_confidence = shared

    return image_target_confidence, text_target_confidence
