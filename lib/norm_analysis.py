"""Shared model-loading and encoding utilities for the evaluation scripts.

Slimmed from a larger legacy analysis CLI: what remains is exactly the set of
helpers the reproduce/ pipeline uses — checkpoint resolution, importing the
bundled vmf_clip fork, dataset-split defaults, model loading, and raw
(pre-normalization) feature encoding with norm fallbacks.
"""

from __future__ import annotations

import importlib
import re
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import retrieval_base as base


REPO_ROOT = Path(__file__).resolve().parents[1]
# Both the vMF-CLIP models and the OpenCLIP baselines share the ViT-B/32
# architecture, so the bundled fork can load either checkpoint for evaluation.
OPENCLIP_SRC = REPO_ROOT / "vMF_CLIP" / "src"
VMF_CLIP_SRC = REPO_ROOT / "vMF_CLIP" / "src"
BOUNDED_METRICS = ("R@1", "R@5", "R@10", "MRR")
PRIMARY_RETRIEVAL_METRICS = ("R@1", "R@5", "R@10")


def natural_key(string_: str) -> list[Any]:
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", string_.lower())]


def resolve_checkpoint_path(path_like: str | Path) -> Path:
    path = Path(path_like)
    if path.is_file():
        return path

    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    checkpoints_dir = path
    if path.is_dir() and (path / "checkpoints").is_dir():
        checkpoints_dir = path / "checkpoints"

    if not checkpoints_dir.is_dir():
        raise FileNotFoundError(
            f"Expected a checkpoint file or a run/checkpoints directory, got: {path}"
        )

    latest_named = checkpoints_dir / "epoch_latest.pt"
    if latest_named.is_file():
        return latest_named

    epoch_files = sorted(checkpoints_dir.glob("epoch_*.pt"), key=lambda p: natural_key(p.name))
    if epoch_files:
        return epoch_files[-1]

    raise FileNotFoundError(f"No checkpoint files found under: {checkpoints_dir}")


def purge_open_clip_modules() -> None:
    for name in list(sys.modules):
        if name.split(".")[0] in ("open_clip", "vmf_clip"):
            del sys.modules[name]


def import_open_clip_from_source(source_path: Path):
    purge_open_clip_modules()
    source_str = str(source_path)
    if source_str in sys.path:
        sys.path.remove(source_str)
    sys.path.insert(0, source_str)
    open_clip = importlib.import_module("vmf_clip")
    loss_module = importlib.import_module("vmf_clip.loss")
    vmf_ppk_logits = getattr(loss_module, "vmf_ppk_logits", None)
    if vmf_ppk_logits is None:
        vmf_ppk_logits = getattr(loss_module, "ppk_vmf_logits", None)
    if vmf_ppk_logits is None:
        vmf_ppk_logits = base.local_vmf_ppk_logits
    return open_clip, vmf_ppk_logits


def find_model_run_name(model_path: Path) -> str:
    helper = getattr(base, "find_model_run_name", None)
    if callable(helper):
        return helper(model_path)
    if model_path.parent.name == "checkpoints":
        return model_path.parent.parent.name
    return model_path.stem


def default_split_for_data(data_arg: str | None) -> str | None:
    helper = getattr(base, "default_split_for_data", None)
    if callable(helper):
        return helper(data_arg)
    if data_arg is None:
        return None
    normalized = str(data_arg).lower()
    if "flickr" in normalized or "wit" in normalized:
        return "test"
    return None


def load_model(
    source_path: Path,
    model_path: Path,
    model_name_cli: str | None,
    device: torch.device,
):
    open_clip, vmf_ppk_logits = import_open_clip_from_source(source_path)
    state_dict, metadata = base.load_checkpoint_state(model_path)
    model_name = model_name_cli or base.infer_model_name(model_path, metadata)
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=None,
        load_weights=False,
        output_dict=True,
    )
    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.unexpected_keys:
        print(f"Warning: unexpected checkpoint keys for {model_path.name}: {incompatible.unexpected_keys[:8]}")
    if incompatible.missing_keys:
        print(f"Warning: missing model keys for {model_path.name}: {incompatible.missing_keys[:8]}")
    model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, tokenizer, preprocess, vmf_ppk_logits, metadata, model_name


class RetrievalImageDataset(Dataset):
    def __init__(self, records: list[Any], preprocess: Any):
        self.records = records
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        record = self.records[index]
        try:
            image = base.extract_image(record)
        except KeyError:
            if isinstance(record, dict):
                if "image" in record:
                    image = record["image"]
                elif "img" in record:
                    image = record["img"]
                else:
                    raise
            else:
                raise
        return self.preprocess(ensure_pil_rgb(image))


def ensure_pil_rgb(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, dict):
        if isinstance(image.get("bytes"), bytes):
            return Image.open(BytesIO(image["bytes"])).convert("RGB")
        if image.get("path"):
            return Image.open(image["path"]).convert("RGB")
        if isinstance(image.get("image"), Image.Image):
            return image["image"].convert("RGB")
    raise TypeError(f"Unsupported image type for retrieval preprocessing: {type(image)!r}")


@torch.no_grad()
def raw_encode_image_features(model: torch.nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(model, "encode_image"):
        raw = model.encode_image(images, normalize=False)
    else:
        output = model(image=images)
        raw = base.get_output_value(output, "image_features", 0)
        if raw is None:
            raise RuntimeError("Model did not expose raw image features.")
    raw = raw.float()
    norm = raw.norm(dim=-1)
    return raw, norm


@torch.no_grad()
def raw_encode_text_features(model: torch.nn.Module, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(model, "encode_text"):
        raw = model.encode_text(tokens, normalize=False)
    else:
        output = model(text=tokens)
        raw = base.get_output_value(output, "text_features", 1)
        if raw is None:
            raise RuntimeError("Model did not expose raw text features.")
    raw = raw.float()
    norm = raw.norm(dim=-1)
    return raw, norm


@torch.no_grad()
def encode_images_with_norm_fallback(
    model: torch.nn.Module,
    records: list[Any],
    preprocess: Any,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    need_kappa: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    dataset = RetrievalImageDataset(records, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    feature_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []
    kappa_parts: list[torch.Tensor] = []
    for images in tqdm(loader, desc="Encoding images"):
        images = images.to(device, non_blocking=True)
        if need_kappa:
            output = model(image=images)
            mu = base.get_output_value(output, "image_features", 0)
            kappa = base.get_kappa_value(output, "image_kappa", "image_rho", 3, "kappa")
            norm = base.get_output_value(output, "image_norm", 3)
            if mu is None or norm is None:
                raw_mu, raw_norm = raw_encode_image_features(model, images)
                if mu is None:
                    mu = F.normalize(raw_mu, dim=-1)
                if norm is None:
                    norm = raw_norm
            feature_parts.append(mu.float().cpu())
            norm_parts.append(norm.float().view(-1).cpu())
            if kappa is not None:
                kappa_parts.append(kappa.float().view(-1).cpu())
        else:
            raw_mu, raw_norm = raw_encode_image_features(model, images)
            feature_parts.append(F.normalize(raw_mu, dim=-1).cpu())
            norm_parts.append(raw_norm.float().view(-1).cpu())
    return torch.cat(feature_parts), (torch.cat(kappa_parts) if kappa_parts else None), torch.cat(norm_parts)


@torch.no_grad()
def encode_texts_with_norm_fallback(
    model: torch.nn.Module,
    tokenizer: Any,
    captions: list[str],
    batch_size: int,
    device: torch.device,
    need_kappa: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    feature_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []
    kappa_parts: list[torch.Tensor] = []
    for start in tqdm(range(0, len(captions), batch_size), desc="Encoding texts"):
        tokens = tokenizer(captions[start : start + batch_size]).to(device)
        if need_kappa:
            output = model(text=tokens)
            mu = base.get_output_value(output, "text_features", 1)
            kappa = base.get_kappa_value(output, "text_kappa", "text_rho", 4, "kappa")
            norm = base.get_output_value(output, "text_norm", 4)
            if mu is None or norm is None:
                raw_mu, raw_norm = raw_encode_text_features(model, tokens)
                if mu is None:
                    mu = F.normalize(raw_mu, dim=-1)
                if norm is None:
                    norm = raw_norm
            feature_parts.append(mu.float().cpu())
            norm_parts.append(norm.float().view(-1).cpu())
            if kappa is not None:
                kappa_parts.append(kappa.float().view(-1).cpu())
        else:
            raw_mu, raw_norm = raw_encode_text_features(model, tokens)
            feature_parts.append(F.normalize(raw_mu, dim=-1).cpu())
            norm_parts.append(raw_norm.float().view(-1).cpu())
    return torch.cat(feature_parts), (torch.cat(kappa_parts) if kappa_parts else None), torch.cat(norm_parts)

