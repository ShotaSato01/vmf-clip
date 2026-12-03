#!/usr/bin/env python3
"""OpenCLIP / vMF-CLIP retrieval ablation.

This script evaluates the following retrieval conditions:

A. OpenCLIP + cosine
B. OpenCLIP + PPK using OpenCLIP norm-derived kappa
C. vMF-CLIP + cosine
D. vMF-CLIP + PPK using vMF-CLIP norm-derived kappa
E. vMF-CLIP + PPK with shuffled kappa
F. vMF-CLIP + PPK with constant kappa

Important implementation detail:
- For vMF / PPK scoring, this script always computes an image-text score
  matrix of shape [N_image, N_text] using:

      vmf_ppk_logits(image_mu, text_mu, image_kappa, text_kappa)

  It then computes:
      I2T ranks from score_matrix
      T2I ranks from score_matrix.T

  This avoids calling the PPK function with text/image order reversed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
from norm_analysis import (
    OPENCLIP_SRC,
    VMF_CLIP_SRC,
    default_split_for_data,
    encode_images_with_norm_fallback,
    encode_texts_with_norm_fallback,
    import_open_clip_from_source,
    resolve_checkpoint_path,
)


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_COVERAGES = (1.0, 0.5, 0.2, 0.1)
EPS = 1e-6

STANDARD_COLUMNS = [
    "Dataset",
    "Encoder",
    "Score",
    "I2T_R@1",
    "I2T_R@10",
    "T2I_R@1",
    "T2I_R@10",
]

SELECTIVE_COLUMNS = [
    "Dataset",
    "Direction",
    "Encoder",
    "Score",
    "RankingSignal",
    "Coverage",
    "Recall@10",
]

BOOTSTRAP_COLUMNS = [
    "Dataset",
    "Direction",
    "Encoder",
    "Score",
    "RankingSignal",
    "Coverage",
    "Metric",
    "mean",
    "ci_lower",
    "ci_upper",
]


class RetrievalImageDataset(Dataset):
    def __init__(self, records: list[Any], preprocess: Any):
        self.records = records
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = extract_image_like(self.records[index])
        return self.preprocess(ensure_pil_rgb(image))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OpenCLIP / vMF-CLIP retrieval ablations."
    )
    parser.add_argument("--openclip-model-path", required=True)
    parser.add_argument("--vmf-model-path", required=True)

    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-samples", type=int, default=None)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--score-chunk-size", type=int, default=256)

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    parser.add_argument("--openclip-model-name", default=None)
    parser.add_argument("--vmf-model-name", default=None)
    parser.add_argument("--openclip-source-path", default=str(OPENCLIP_SRC))
    parser.add_argument("--vmf-source-path", default=str(VMF_CLIP_SRC))

    parser.add_argument("--coverages", default="1.0,0.5,0.2,0.1")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--features-root", default="outputs/ablation/features")
    parser.add_argument("--ablations-root", default="outputs/ablation/csv")
    parser.add_argument("--figures-root", default="outputs/ablation/figures")
    parser.add_argument("--debug-root", default="outputs/ablation/debug")
    parser.add_argument("--logs-root", default="outputs/ablation/logs")
    # kappa is reconstructed with the model's trained target confidence
    # (c0 = 0.3 for the paper's main models); it must match the training-time
    # operating point, since it sets the norm-to-kappa scale (~168 at c0=0.3).
    parser.add_argument("--target-confidence", type=float, default=0.3)

    return parser.parse_args()


def parse_coverages(raw: str) -> list[float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("At least one coverage value is required.")
    if any(not (0.0 < v <= 1.0) for v in values):
        raise ValueError(f"Coverage values must be in (0, 1], got {values}.")
    if any(left < right for left, right in zip(values, values[1:])):
        raise ValueError(f"Coverage values must be descending, got {values}.")
    return values


def resolve_output_path(path_arg: str) -> Path:
    path = Path(path_arg)
    return path if path.is_absolute() else REPO_ROOT / path


def dataset_output_name(label: str) -> str:
    mapping = {
        "coco": "coco",
        "flickr": "flickr30k",
        "flickr30k": "flickr30k",
        "wit": "wit",
        "wit-en": "wit",
        "wit_en": "wit",
    }
    return mapping.get(label.lower(), label.lower())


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
    raise TypeError(f"Unsupported image type: {type(image)!r}")


def extract_image_like(record: Any) -> Any:
    try:
        return base.extract_image(record)
    except Exception:
        if isinstance(record, dict):
            for key in ("image", "img", "jpg"):
                if key in record:
                    return record[key]
        raise


def extract_record_identifier(record: Any, fallback_index: int) -> str:
    if isinstance(record, dict):
        for key in ("image_id", "id", "img_id", "filename", "file_name", "path"):
            value = record.get(key)
            if value is not None:
                return str(value)

        image_value = record.get("image")
        if isinstance(image_value, dict) and image_value.get("path"):
            return str(image_value["path"])
        if isinstance(image_value, (str, Path)):
            return str(image_value)

    return str(fallback_index)


def normalize_positive_mapping(positives: Any) -> list[list[int]]:
    normalized: list[list[int]] = []
    for item in positives:
        if isinstance(item, set):
            normalized.append(sorted(int(i) for i in item))
        elif isinstance(item, torch.Tensor):
            if item.ndim == 0:
                normalized.append([int(item.item())])
            else:
                normalized.append([int(i) for i in item.view(-1).tolist()])
        elif isinstance(item, (list, tuple)):
            normalized.append([int(i) for i in item])
        else:
            normalized.append([int(item)])
    return normalized


def load_model(
    *,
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
        print(
            f"Warning: unexpected checkpoint keys for {model_path.name}: "
            f"{incompatible.unexpected_keys[:8]}"
        )
    if incompatible.missing_keys:
        print(
            f"Warning: missing model keys for {model_path.name}: "
            f"{incompatible.missing_keys[:8]}"
        )

    model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    return model, tokenizer, preprocess, vmf_ppk_logits, metadata, model_name


@torch.no_grad()
def encode_raw_image_features(
    model: torch.nn.Module,
    records: list[Any],
    preprocess: Any,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dataset = RetrievalImageDataset(records, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    z_parts: list[torch.Tensor] = []
    mu_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []

    for images in tqdm(loader, desc="Encoding images"):
        images = images.to(device, non_blocking=True)
        z = model.encode_image(images, normalize=False).float()
        z_parts.append(z.cpu())
        mu_parts.append(F.normalize(z, dim=-1).cpu())
        norm_parts.append(z.norm(dim=-1).cpu())

    return torch.cat(z_parts), torch.cat(mu_parts), torch.cat(norm_parts)


@torch.no_grad()
def encode_raw_text_features(
    model: torch.nn.Module,
    tokenizer: Any,
    captions: list[str],
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_parts: list[torch.Tensor] = []
    mu_parts: list[torch.Tensor] = []
    norm_parts: list[torch.Tensor] = []

    for start in tqdm(range(0, len(captions), batch_size), desc="Encoding texts"):
        tokens = tokenizer(captions[start : start + batch_size]).to(device)
        z = model.encode_text(tokens, normalize=False).float()
        z_parts.append(z.cpu())
        mu_parts.append(F.normalize(z, dim=-1).cpu())
        norm_parts.append(z.norm(dim=-1).cpu())

    return torch.cat(z_parts), torch.cat(mu_parts), torch.cat(norm_parts)


def search_reference_norm(metadata: Any, tower: str) -> float | None:
    preferred = {
        "image": (
            "image_reference_norm",
            "image_mean_norm",
            "mean_image_norm",
            "image_norm_mean",
            "train_image_norm_mean",
        ),
        "text": (
            "text_reference_norm",
            "text_mean_norm",
            "mean_text_norm",
            "text_norm_mean",
            "train_text_norm_mean",
        ),
    }[tower]

    def scalar(value: Any) -> float | None:
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            return float(value.item())
        if isinstance(value, (int, float)):
            return float(value)
        return None

    def walk(node: Any) -> float | None:
        if isinstance(node, dict):
            for key in preferred:
                if key in node:
                    value = scalar(node[key])
                    if value is not None:
                        return value
            for value in node.values():
                found = walk(value)
                if found is not None:
                    return found
        elif isinstance(node, (list, tuple)):
            for item in node:
                found = walk(item)
                if found is not None:
                    return found
        return None

    return walk(metadata)


def resolve_reference_norm(
    metadata: Any,
    tower: str,
    eval_norm: torch.Tensor,
) -> tuple[float, str]:
    meta_value = search_reference_norm(metadata, tower)
    if meta_value is not None:
        return float(meta_value), "metadata"
    return float(eval_norm.float().mean().item()), "eval_mean"


def norm_to_kappa(
    norm: torch.Tensor,
    reference_norm: float,
    c0: float = 0.3,
    d: int = 512,
    eps: float = EPS,
    kappa_max: float = 1e4,
) -> torch.Tensor:
    beta = reference_norm * (1.0 - c0) / c0
    c = norm / (norm + beta)
    c = c.clamp(min=eps, max=1.0 - eps)
    # Banerjee et al. (2005) MLE approximation: kappa = c (d - c^2) / (1 - c^2),
    # clamped to the same kappa_max used by the training loss so that training
    # and evaluation share one norm-to-kappa mapping (the clamp is inactive for
    # all realized norms of the paper's models; see the warning below).
    kappa = c * (d - c.square()) / (1.0 - c.square())
    if kappa_max is not None and bool((kappa > kappa_max).any()):
        import warnings
        warnings.warn(
            f"norm_to_kappa: {int((kappa > kappa_max).sum())} value(s) hit the "
            f"kappa_max={kappa_max:g} clamp; training/evaluation consistency holds, "
            "but this regime was not exercised by the paper's experiments.")
        kappa = kappa.clamp(max=kappa_max)
    return kappa


def ranks_from_score_matrix(
    *,
    score_matrix: torch.Tensor,
    positives: list[list[int]],
) -> torch.Tensor:
    """Compute best-positive rank for each query.

    Args:
        score_matrix: [N_query, N_candidate]
        positives: positives[q] is a list of correct candidate indices.

    Returns:
        1-indexed ranks, shape [N_query].
    """
    ranks = torch.empty(score_matrix.size(0), dtype=torch.long)

    for q in range(score_matrix.size(0)):
        scores = score_matrix[q]
        pos = torch.tensor(positives[q], dtype=torch.long)
        best_positive = scores[pos].max()
        ranks[q] = int((scores > best_positive).sum().item()) + 1

    return ranks


def metrics_from_ranks(ranks: torch.Tensor) -> dict[str, float]:
    return {
        "R@1": float((ranks <= 1).float().mean().item()),
        "R@10": float((ranks <= 10).float().mean().item()),
    }


@torch.no_grad()
def compute_vmf_score_matrix(
    *,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_kappa: torch.Tensor,
    text_kappa: torch.Tensor,
    vmf_ppk_logits: Any,
    chunk_size: int,
) -> torch.Tensor:
    """Compute image-text PPK score matrix with fixed image/text argument order.

    Returns:
        score_matrix: [N_image, N_text]
    """
    score_parts: list[torch.Tensor] = []

    for start in tqdm(range(0, image_mu.size(0), chunk_size), desc="Computing PPK score matrix"):
        end = min(start + chunk_size, image_mu.size(0))

        score_chunk = vmf_ppk_logits(
            image_mu[start:end],
            text_mu,
            image_kappa[start:end],
            text_kappa,
        )

        score_parts.append(score_chunk.detach().float().cpu())

    return torch.cat(score_parts, dim=0)


@torch.no_grad()
def compute_cosine_score_matrix(
    *,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Compute image-text cosine score matrix with shape [N_image, N_text]."""
    score_parts: list[torch.Tensor] = []

    for start in tqdm(range(0, image_mu.size(0), chunk_size), desc="Computing cosine score matrix"):
        end = min(start + chunk_size, image_mu.size(0))
        score_chunk = image_mu[start:end] @ text_mu.T
        score_parts.append(score_chunk.detach().float().cpu())

    return torch.cat(score_parts, dim=0)


def compute_cosine_metrics_safe(
    *,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_to_text: list[list[int]],
    text_to_image: list[list[int]],
    chunk_size: int,
) -> tuple[dict[str, float], torch.Tensor, dict[str, float], torch.Tensor]:
    """Compute I2T/T2I cosine metrics from a fixed [image, text] score matrix."""
    score_matrix = compute_cosine_score_matrix(
        image_mu=image_mu,
        text_mu=text_mu,
        chunk_size=chunk_size,
    )

    i2t_ranks = ranks_from_score_matrix(
        score_matrix=score_matrix,
        positives=image_to_text,
    )

    t2i_ranks = ranks_from_score_matrix(
        score_matrix=score_matrix.T,
        positives=text_to_image,
    )

    i2t_metrics = metrics_from_ranks(i2t_ranks)
    t2i_metrics = metrics_from_ranks(t2i_ranks)

    return i2t_metrics, i2t_ranks, t2i_metrics, t2i_ranks


def compute_vmf_metrics_safe(
    *,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_to_text: list[list[int]],
    text_to_image: list[list[int]],
    image_kappa: torch.Tensor,
    text_kappa: torch.Tensor,
    vmf_ppk_logits: Any,
    chunk_size: int,
) -> tuple[dict[str, float], torch.Tensor, dict[str, float], torch.Tensor]:
    """Compute I2T/T2I metrics from a fixed [image, text] PPK matrix.

    This avoids passing text/image order into vmf_ppk_logits.
    """
    score_matrix = compute_vmf_score_matrix(
        image_mu=image_mu,
        text_mu=text_mu,
        image_kappa=image_kappa,
        text_kappa=text_kappa,
        vmf_ppk_logits=vmf_ppk_logits,
        chunk_size=chunk_size,
    )

    i2t_ranks = ranks_from_score_matrix(
        score_matrix=score_matrix,
        positives=image_to_text,
    )

    t2i_ranks = ranks_from_score_matrix(
        score_matrix=score_matrix.T,
        positives=text_to_image,
    )

    i2t_metrics = metrics_from_ranks(i2t_ranks)
    t2i_metrics = metrics_from_ranks(t2i_ranks)

    return i2t_metrics, i2t_ranks, t2i_metrics, t2i_ranks


def compute_metrics(
    *,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_to_text: list[list[int]],
    text_to_image: list[list[int]],
    score_type: str,
    vmf_ppk_logits: Any | None,
    image_kappa: torch.Tensor | None,
    text_kappa: torch.Tensor | None,
    chunk_size: int,
) -> tuple[dict[str, float], torch.Tensor, dict[str, float], torch.Tensor]:
    if score_type == "cosine":
        return compute_cosine_metrics_safe(
            image_mu=image_mu,
            text_mu=text_mu,
            image_to_text=image_to_text,
            text_to_image=text_to_image,
            chunk_size=chunk_size,
        )

    if score_type == "vmf":
        if vmf_ppk_logits is None:
            raise ValueError("vmf_ppk_logits is required for score_type='vmf'.")
        if image_kappa is None or text_kappa is None:
            raise ValueError("image_kappa and text_kappa are required for score_type='vmf'.")

        return compute_vmf_metrics_safe(
            image_mu=image_mu,
            text_mu=text_mu,
            image_to_text=image_to_text,
            text_to_image=text_to_image,
            image_kappa=image_kappa,
            text_kappa=text_kappa,
            vmf_ppk_logits=vmf_ppk_logits,
            chunk_size=chunk_size,
        )

    raise ValueError(f"Unsupported score_type: {score_type!r}")


def compute_result_row(
    *,
    dataset: str,
    encoder: str,
    score: str,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_to_text: list[list[int]],
    text_to_image: list[list[int]],
    score_type: str,
    vmf_ppk_logits: Any | None,
    image_kappa: torch.Tensor | None,
    text_kappa: torch.Tensor | None,
    chunk_size: int,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    i2t_metrics, i2t_ranks, t2i_metrics, t2i_ranks = compute_metrics(
        image_mu=image_mu,
        text_mu=text_mu,
        image_to_text=image_to_text,
        text_to_image=text_to_image,
        score_type=score_type,
        vmf_ppk_logits=vmf_ppk_logits,
        image_kappa=image_kappa,
        text_kappa=text_kappa,
        chunk_size=chunk_size,
    )

    row = {
        "Dataset": dataset,
        "Encoder": encoder,
        "Score": score,
        "I2T_R@1": float(i2t_metrics["R@1"]),
        "I2T_R@10": float(i2t_metrics["R@10"]),
        "T2I_R@1": float(t2i_metrics["R@1"]),
        "T2I_R@10": float(t2i_metrics["R@10"]),
    }

    return row, i2t_ranks, t2i_ranks


def bootstrap_binary_metric(
    values: np.ndarray,
    num_bootstrap: int,
    seed: int,
) -> tuple[float, float, float]:
    mean = float(values.mean()) if values.size else float("nan")
    if values.size == 0:
        return mean, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    n = values.shape[0]
    samples = np.empty(num_bootstrap, dtype=np.float64)

    for idx in range(num_bootstrap):
        chosen = rng.integers(0, n, size=n)
        samples[idx] = float(values[chosen].mean())

    lower, upper = np.percentile(samples, [2.5, 97.5])
    return mean, float(lower), float(upper)


def selective_recall_at_k(
    ranks: torch.Tensor,
    reliability: torch.Tensor,
    coverage: float,
    k: int = 10,
) -> float:
    n = int(ranks.numel())
    kept = max(1, min(n, int(math.ceil(n * coverage))))
    order = torch.argsort(reliability.detach().float().cpu(), descending=True)
    kept_ranks = ranks.detach().cpu()[order[:kept]]
    return float((kept_ranks <= k).float().mean().item())


def bootstrap_selective_recall(
    ranks: torch.Tensor,
    reliability: torch.Tensor,
    coverage: float,
    num_bootstrap: int,
    seed: int,
    k: int = 10,
) -> tuple[float, float, float]:
    mean = selective_recall_at_k(ranks, reliability, coverage, k=k)

    ranks_np = ranks.detach().cpu().numpy()
    reliability_np = reliability.detach().float().cpu().numpy()

    rng = np.random.default_rng(seed)
    n = ranks_np.shape[0]
    samples = np.empty(num_bootstrap, dtype=np.float64)

    for idx in range(num_bootstrap):
        chosen = rng.integers(0, n, size=n)
        sample_ranks = ranks_np[chosen]
        sample_rel = reliability_np[chosen]

        kept = max(1, min(n, int(math.ceil(n * coverage))))
        order = np.argsort(-sample_rel, kind="stable")
        samples[idx] = float(np.mean((sample_ranks[order[:kept]] <= k).astype(np.float64)))

    lower, upper = np.percentile(samples, [2.5, 97.5])
    return mean, float(lower), float(upper)


def make_shuffled(values: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    perm = torch.randperm(values.numel(), generator=generator)
    return values.detach().cpu()[perm]


def make_random_reliability(length: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.rand(length, generator=generator)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def tensor_stats(values: torch.Tensor) -> dict[str, float]:
    x = values.detach().float().cpu()
    return {
        "mean": float(x.mean().item()),
        "std": float(x.std(unbiased=False).item()),
        "min": float(x.min().item()),
        "max": float(x.max().item()),
        "median": float(x.median().item()),
    }


def compare_feature_extraction_optional(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    preprocess: Any,
    records: list[Any],
    captions: list[str],
    batch_size: int,
    text_batch_size: int,
    num_workers: int,
    device: torch.device,
) -> dict[str, Any]:
    """Optional sanity check against fallback encoder utilities."""
    check_records = records[: min(len(records), batch_size)]
    check_captions = captions[: min(len(captions), text_batch_size)]

    image_z_raw, image_mu_raw, image_norm_raw = encode_raw_image_features(
        model,
        check_records,
        preprocess,
        batch_size,
        num_workers,
        device,
    )
    text_z_raw, text_mu_raw, text_norm_raw = encode_raw_text_features(
        model,
        tokenizer,
        check_captions,
        text_batch_size,
        device,
    )

    result: dict[str, Any] = {
        "performed": True,
        "note": "Compared raw encode outputs against fallback outputs when compatible.",
        "image_norm_mean": float(image_norm_raw.mean().item()),
        "text_norm_mean": float(text_norm_raw.mean().item()),
    }

    try:
        image_fallback = encode_images_with_norm_fallback(
            model,
            check_records,
            preprocess,
            batch_size,
            num_workers,
            device,
            need_kappa=False,
        )
        text_fallback = encode_texts_with_norm_fallback(
            model,
            tokenizer,
            check_captions,
            text_batch_size,
            device,
            need_kappa=False,
        )

        image_mu_ref = image_fallback[0]
        image_norm_ref = image_fallback[-1]
        text_mu_ref = text_fallback[0]
        text_norm_ref = text_fallback[-1]

        result.update(
            {
                "image_mu_max_abs_diff": float((image_mu_raw - image_mu_ref).abs().max().item()),
                "image_mu_mean_abs_diff": float((image_mu_raw - image_mu_ref).abs().mean().item()),
                "image_norm_max_abs_diff": float((image_norm_raw - image_norm_ref).abs().max().item()),
                "image_norm_mean_abs_diff": float((image_norm_raw - image_norm_ref).abs().mean().item()),
                "text_mu_max_abs_diff": float((text_mu_raw - text_mu_ref).abs().max().item()),
                "text_mu_mean_abs_diff": float((text_mu_raw - text_mu_ref).abs().mean().item()),
                "text_norm_max_abs_diff": float((text_norm_raw - text_norm_ref).abs().max().item()),
                "text_norm_mean_abs_diff": float((text_norm_raw - text_norm_ref).abs().mean().item()),
            }
        )
    except Exception as exc:
        result.update(
            {
                "performed": False,
                "error": repr(exc),
            }
        )

    return result


def verify_ppk_wrapper(
    *,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_kappa: torch.Tensor,
    text_kappa: torch.Tensor,
    vmf_ppk_logits: Any,
) -> dict[str, Any]:
    """Check that direct vmf_ppk_logits call returns a valid score matrix."""
    take_i = min(16, image_mu.shape[0])
    take_t = min(64, text_mu.shape[0])

    image_mu_small = image_mu[:take_i]
    text_mu_small = text_mu[:take_t]
    image_kappa_small = image_kappa[:take_i]
    text_kappa_small = text_kappa[:take_t]

    score = vmf_ppk_logits(
        image_mu_small,
        text_mu_small,
        image_kappa_small,
        text_kappa_small,
    ).float().cpu()

    return {
        "score_shape": list(score.shape),
        "score_min": float(score.min().item()),
        "score_max": float(score.max().item()),
        "score_mean": float(score.mean().item()),
        "score_std": float(score.std(unbiased=False).item()),
        "has_nan": bool(torch.isnan(score).any().item()),
        "has_inf": bool(torch.isinf(score).any().item()),
    }


def add_standard_bootstrap_rows(
    *,
    dataset: str,
    encoder: str,
    score: str,
    direction: str,
    ranks: torch.Tensor,
    num_bootstrap: int,
    seed: int,
    rows: list[dict[str, Any]],
) -> None:
    for metric_name, threshold in (("R@1", 1), ("R@10", 10)):
        values = (ranks.detach().cpu().numpy() <= threshold).astype(np.float64)
        mean, ci_lower, ci_upper = bootstrap_binary_metric(
            values,
            num_bootstrap,
            seed + threshold,
        )
        rows.append(
            {
                "Dataset": dataset,
                "Direction": direction,
                "Encoder": encoder,
                "Score": score,
                "RankingSignal": "",
                "Coverage": "",
                "Metric": metric_name,
                "mean": mean,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
            }
        )


def add_selective_rows(
    *,
    dataset: str,
    direction: str,
    encoder: str,
    score: str,
    ranking_signal: str,
    ranks: torch.Tensor,
    reliability: torch.Tensor,
    coverages: list[float],
    num_bootstrap: int,
    seed: int,
    selective_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
) -> None:
    for coverage_index, coverage in enumerate(coverages):
        recall = selective_recall_at_k(ranks, reliability, coverage, k=10)
        selective_rows.append(
            {
                "Dataset": dataset,
                "Direction": direction,
                "Encoder": encoder,
                "Score": score,
                "RankingSignal": ranking_signal,
                "Coverage": coverage,
                "Recall@10": recall,
            }
        )

        mean, ci_lower, ci_upper = bootstrap_selective_recall(
            ranks,
            reliability,
            coverage,
            num_bootstrap,
            seed + 1000 * coverage_index,
            k=10,
        )
        bootstrap_rows.append(
            {
                "Dataset": dataset,
                "Direction": direction,
                "Encoder": encoder,
                "Score": score,
                "RankingSignal": ranking_signal,
                "Coverage": coverage,
                "Metric": "Recall@10",
                "mean": mean,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
            }
        )


def format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.10g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))

    text = str(value)
    if text == "" or any(char in text for char in ":#[]{}-,&*!?|>'\"%@`"):
        return json.dumps(text, ensure_ascii=False)
    return text


def dump_yaml_value(value: Any, indent: int = 0) -> list[str]:
    prefix = " " * indent

    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}{key}:")
                lines.extend(dump_yaml_value(item, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {format_yaml_scalar(item)}")
        return lines

    if isinstance(value, list):
        lines = []
        for item in value:
            if isinstance(item, (dict, list)):
                lines.append(f"{prefix}-")
                lines.extend(dump_yaml_value(item, indent + 2))
            else:
                lines.append(f"{prefix}- {format_yaml_scalar(item)}")
        return lines

    return [f"{prefix}{format_yaml_scalar(value)}"]


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(dump_yaml_value(payload)))
        handle.write("\n")


def get_matplotlib_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def filtered_plot_rows(selective_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in selective_rows if row["Score"] != "PPK-constant-kappa"]


def plot_average(
    selective_rows: list[dict[str, Any]],
    coverages: list[float],
    output_path: Path,
) -> None:
    plt = get_matplotlib_pyplot()

    specs = [
        ("OpenCLIP", "Cosine", "query_norm", "OpenCLIP cosine / norm"),
        ("OpenCLIP", "PPK", "query_kappa", "OpenCLIP PPK / kappa"),
        ("vMF-CLIP", "Cosine", "query_kappa", "vMF cosine / kappa"),
        ("vMF-CLIP", "PPK", "query_kappa", "vMF PPK / kappa"),
        ("vMF-CLIP", "PPK-shuffled-kappa", "shuffled_query_kappa", "vMF PPK / shuffled kappa"),
        ("OpenCLIP", "Cosine", "random_order", "random"),
    ]

    rows = filtered_plot_rows(selective_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)

    for ax, direction in zip(axes, ("i2t", "t2i")):
        for encoder, score, ranking_signal, label in specs:
            ys = []
            for coverage in coverages:
                matched = [
                    float(row["Recall@10"])
                    for row in rows
                    if row["Direction"] == direction
                    and row["Encoder"] == encoder
                    and row["Score"] == score
                    and row["RankingSignal"] == ranking_signal
                    and abs(float(row["Coverage"]) - coverage) < 1e-9
                ]
                if matched:
                    ys.append(float(np.mean(matched)))

            if len(ys) == len(coverages):
                ax.plot(coverages, ys, marker="o", linewidth=2, label=label)

        ax.set_title(direction.upper())
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Recall@10")
        ax.set_xticks(coverages)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def plot_by_dataset(
    selective_rows: list[dict[str, Any]],
    coverages: list[float],
    output_path: Path,
) -> None:
    plt = get_matplotlib_pyplot()

    rows = filtered_plot_rows(selective_rows)
    datasets: list[str] = []
    for row in rows:
        if row["Dataset"] not in datasets:
            datasets.append(row["Dataset"])

    specs = [
        ("OpenCLIP", "Cosine", "query_norm", "OpenCLIP cosine / norm"),
        ("OpenCLIP", "PPK", "query_kappa", "OpenCLIP PPK / kappa"),
        ("vMF-CLIP", "Cosine", "query_kappa", "vMF cosine / kappa"),
        ("vMF-CLIP", "PPK", "query_kappa", "vMF PPK / kappa"),
        ("vMF-CLIP", "PPK-shuffled-kappa", "shuffled_query_kappa", "vMF PPK / shuffled kappa"),
        ("OpenCLIP", "Cosine", "random_order", "random"),
    ]

    fig, axes = plt.subplots(
        max(1, len(datasets)),
        2,
        figsize=(11, 3.6 * max(1, len(datasets))),
        sharey=True,
    )

    if len(datasets) == 1:
        axes = np.array([axes])

    for row_idx, dataset in enumerate(datasets):
        for col_idx, direction in enumerate(("i2t", "t2i")):
            ax = axes[row_idx, col_idx]

            for encoder, score, ranking_signal, label in specs:
                ys = []
                for coverage in coverages:
                    matched = [
                        float(row["Recall@10"])
                        for row in rows
                        if row["Dataset"] == dataset
                        and row["Direction"] == direction
                        and row["Encoder"] == encoder
                        and row["Score"] == score
                        and row["RankingSignal"] == ranking_signal
                        and abs(float(row["Coverage"]) - coverage) < 1e-9
                    ]
                    if matched:
                        ys.append(float(np.mean(matched)))

                if len(ys) == len(coverages):
                    ax.plot(coverages, ys, marker="o", linewidth=2, label=label)

            ax.set_title(f"{dataset} {direction.upper()}")
            ax.set_xlabel("Coverage")
            ax.set_ylabel("Recall@10")
            ax.set_xticks(coverages)
            ax.set_ylim(0.0, 1.0)
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    coverages = parse_coverages(args.coverages)
    device = torch.device(args.device)

    openclip_model_path = resolve_checkpoint_path(args.openclip_model_path)
    vmf_model_path = resolve_checkpoint_path(args.vmf_model_path)

    openclip_source_path = Path(args.openclip_source_path)
    vmf_source_path = Path(args.vmf_source_path)

    features_root = resolve_output_path(args.features_root)
    ablations_root = resolve_output_path(args.ablations_root)
    figures_root = resolve_output_path(args.figures_root)
    debug_root = resolve_output_path(args.debug_root)
    logs_root = resolve_output_path(args.logs_root)

    openclip_model, openclip_tokenizer, openclip_preprocess, _, openclip_metadata, openclip_model_name = load_model(
        source_path=openclip_source_path,
        model_path=openclip_model_path,
        model_name_cli=args.openclip_model_name,
        device=device,
    )

    vmf_model, vmf_tokenizer, vmf_preprocess, vmf_ppk_logits, vmf_metadata, vmf_model_name = load_model(
        source_path=vmf_source_path,
        model_path=vmf_model_path,
        model_name_cli=args.vmf_model_name,
        device=device,
    )

    standard_rows: list[dict[str, Any]] = []
    selective_rows: list[dict[str, Any]] = []
    bootstrap_standard_rows: list[dict[str, Any]] = []
    bootstrap_selective_rows: list[dict[str, Any]] = []

    datasets_config: dict[str, Any] = {}
    kappa_config: dict[str, Any] = {}
    feature_stats_config: dict[str, Any] = {}

    first_dataset_debug: dict[str, Any] | None = None

    requested_jobs = base.resolve_dataset_jobs(args.data)

    for dataset_index, (data_arg, dataset_label) in enumerate(requested_jobs):
        dataset_out = dataset_output_name(dataset_label)
        effective_split = args.split or default_split_for_data(data_arg)

        records = base.load_records(data_arg, effective_split)
        if args.max_samples is not None:
            records = records[: args.max_samples]

        captions, image_to_text, text_to_image = base.build_ground_truth(records)
        image_to_text = normalize_positive_mapping(image_to_text)
        text_to_image = normalize_positive_mapping(text_to_image)

        text_batch_size = args.text_batch_size or args.batch_size

        open_image_z, open_image_mu, open_image_norm = encode_raw_image_features(
            openclip_model,
            records,
            openclip_preprocess,
            args.batch_size,
            args.num_workers,
            device,
        )
        open_text_z, open_text_mu, open_text_norm = encode_raw_text_features(
            openclip_model,
            openclip_tokenizer,
            captions,
            text_batch_size,
            device,
        )

        vmf_image_z, vmf_image_mu, vmf_image_norm = encode_raw_image_features(
            vmf_model,
            records,
            vmf_preprocess,
            args.batch_size,
            args.num_workers,
            device,
        )
        vmf_text_z, vmf_text_mu, vmf_text_norm = encode_raw_text_features(
            vmf_model,
            vmf_tokenizer,
            captions,
            text_batch_size,
            device,
        )

        dim = int(open_image_mu.shape[-1])

        open_image_ref, open_image_ref_source = resolve_reference_norm(
            openclip_metadata,
            "image",
            open_image_norm,
        )
        open_text_ref, open_text_ref_source = resolve_reference_norm(
            openclip_metadata,
            "text",
            open_text_norm,
        )
        vmf_image_ref, vmf_image_ref_source = resolve_reference_norm(
            vmf_metadata,
            "image",
            vmf_image_norm,
        )
        vmf_text_ref, vmf_text_ref_source = resolve_reference_norm(
            vmf_metadata,
            "text",
            vmf_text_norm,
        )

        c0 = args.target_confidence  # training-time operating point (0.3 for the main models)
        open_image_kappa = norm_to_kappa(open_image_norm, open_image_ref, c0=c0, d=dim)
        open_text_kappa = norm_to_kappa(open_text_norm, open_text_ref, c0=c0, d=dim)
        vmf_image_kappa = norm_to_kappa(vmf_image_norm, vmf_image_ref, c0=c0, d=dim)
        vmf_text_kappa = norm_to_kappa(vmf_text_norm, vmf_text_ref, c0=c0, d=dim)

        image_ids = [extract_record_identifier(record, idx) for idx, record in enumerate(records)]
        text_ids = [str(idx) for idx in range(len(captions))]
        ground_truth = {
            "image_to_text": image_to_text,
            "text_to_image": text_to_image,
        }

        dataset_feature_dir = features_root / dataset_out
        save_pt(
            dataset_feature_dir / "openclip_features.pt",
            {
                "image_z": open_image_z,
                "image_mu": open_image_mu,
                "image_norm": open_image_norm,
                "text_z": open_text_z,
                "text_mu": open_text_mu,
                "text_norm": open_text_norm,
                "image_ids": image_ids,
                "text_ids": text_ids,
                "ground_truth": ground_truth,
            },
        )
        save_pt(
            dataset_feature_dir / "vmfclip_features.pt",
            {
                "image_z": vmf_image_z,
                "image_mu": vmf_image_mu,
                "image_norm": vmf_image_norm,
                "text_z": vmf_text_z,
                "text_mu": vmf_text_mu,
                "text_norm": vmf_text_norm,
                "image_ids": image_ids,
                "text_ids": text_ids,
                "ground_truth": ground_truth,
            },
        )

        if dataset_index == 0:
            first_dataset_debug = {
                "feature_extraction_check": compare_feature_extraction_optional(
                    model=vmf_model,
                    tokenizer=vmf_tokenizer,
                    preprocess=vmf_preprocess,
                    records=records,
                    captions=captions,
                    batch_size=args.batch_size,
                    text_batch_size=text_batch_size,
                    num_workers=args.num_workers,
                    device=device,
                ),
                "ppk_score_check": verify_ppk_wrapper(
                    image_mu=vmf_image_mu,
                    text_mu=vmf_text_mu,
                    image_kappa=vmf_image_kappa,
                    text_kappa=vmf_text_kappa,
                    vmf_ppk_logits=vmf_ppk_logits,
                ),
            }

        vmf_image_kappa_shuffled = make_shuffled(vmf_image_kappa, args.seed)
        vmf_text_kappa_shuffled = make_shuffled(vmf_text_kappa, args.seed + 1)

        vmf_image_kappa_constant = torch.full_like(
            vmf_image_kappa,
            float(vmf_image_kappa.mean().item()),
        )
        vmf_text_kappa_constant = torch.full_like(
            vmf_text_kappa,
            float(vmf_text_kappa.mean().item()),
        )

        conditions = [
            {
                "encoder": "OpenCLIP",
                "score": "Cosine",
                "score_type": "cosine",
                "image_mu": open_image_mu,
                "text_mu": open_text_mu,
                "image_kappa": None,
                "text_kappa": None,
                "ranking_signal": "query_norm",
                "i2t_reliability": open_image_norm,
                "t2i_reliability": open_text_norm,
                "include_selective": True,
            },
            {
                "encoder": "OpenCLIP",
                "score": "PPK",
                "score_type": "vmf",
                "image_mu": open_image_mu,
                "text_mu": open_text_mu,
                "image_kappa": open_image_kappa,
                "text_kappa": open_text_kappa,
                "ranking_signal": "query_kappa",
                "i2t_reliability": open_image_kappa,
                "t2i_reliability": open_text_kappa,
                "include_selective": True,
            },
            {
                "encoder": "vMF-CLIP",
                "score": "Cosine",
                "score_type": "cosine",
                "image_mu": vmf_image_mu,
                "text_mu": vmf_text_mu,
                "image_kappa": None,
                "text_kappa": None,
                "ranking_signal": "query_kappa",
                "i2t_reliability": vmf_image_kappa,
                "t2i_reliability": vmf_text_kappa,
                "include_selective": True,
            },
            {
                "encoder": "vMF-CLIP",
                "score": "PPK",
                "score_type": "vmf",
                "image_mu": vmf_image_mu,
                "text_mu": vmf_text_mu,
                "image_kappa": vmf_image_kappa,
                "text_kappa": vmf_text_kappa,
                "ranking_signal": "query_kappa",
                "i2t_reliability": vmf_image_kappa,
                "t2i_reliability": vmf_text_kappa,
                "include_selective": True,
            },
            {
                "encoder": "vMF-CLIP",
                "score": "PPK-shuffled-kappa",
                "score_type": "vmf",
                "image_mu": vmf_image_mu,
                "text_mu": vmf_text_mu,
                "image_kappa": vmf_image_kappa_shuffled,
                "text_kappa": vmf_text_kappa_shuffled,
                "ranking_signal": "shuffled_query_kappa",
                "i2t_reliability": vmf_image_kappa_shuffled,
                "t2i_reliability": vmf_text_kappa_shuffled,
                "include_selective": True,
            },
            {
                "encoder": "vMF-CLIP",
                "score": "PPK-constant-kappa",
                "score_type": "vmf",
                "image_mu": vmf_image_mu,
                "text_mu": vmf_text_mu,
                "image_kappa": vmf_image_kappa_constant,
                "text_kappa": vmf_text_kappa_constant,
                "ranking_signal": "",
                "i2t_reliability": None,
                "t2i_reliability": None,
                "include_selective": False,
            },
        ]

        for condition in conditions:
            logits_fn = vmf_ppk_logits if condition["score_type"] == "vmf" else None

            row, i2t_ranks, t2i_ranks = compute_result_row(
                dataset=dataset_out,
                encoder=condition["encoder"],
                score=condition["score"],
                image_mu=condition["image_mu"],
                text_mu=condition["text_mu"],
                image_to_text=image_to_text,
                text_to_image=text_to_image,
                score_type=condition["score_type"],
                vmf_ppk_logits=logits_fn,
                image_kappa=condition["image_kappa"],
                text_kappa=condition["text_kappa"],
                chunk_size=args.score_chunk_size,
            )
            standard_rows.append(row)

            add_standard_bootstrap_rows(
                dataset=dataset_out,
                encoder=condition["encoder"],
                score=condition["score"],
                direction="i2t",
                ranks=i2t_ranks,
                num_bootstrap=args.bootstrap_samples,
                seed=args.seed,
                rows=bootstrap_standard_rows,
            )
            add_standard_bootstrap_rows(
                dataset=dataset_out,
                encoder=condition["encoder"],
                score=condition["score"],
                direction="t2i",
                ranks=t2i_ranks,
                num_bootstrap=args.bootstrap_samples,
                seed=args.seed + 100,
                rows=bootstrap_standard_rows,
            )

            if condition["include_selective"]:
                add_selective_rows(
                    dataset=dataset_out,
                    direction="i2t",
                    encoder=condition["encoder"],
                    score=condition["score"],
                    ranking_signal=condition["ranking_signal"],
                    ranks=i2t_ranks,
                    reliability=condition["i2t_reliability"],
                    coverages=coverages,
                    num_bootstrap=args.bootstrap_samples,
                    seed=args.seed,
                    selective_rows=selective_rows,
                    bootstrap_rows=bootstrap_selective_rows,
                )
                add_selective_rows(
                    dataset=dataset_out,
                    direction="t2i",
                    encoder=condition["encoder"],
                    score=condition["score"],
                    ranking_signal=condition["ranking_signal"],
                    ranks=t2i_ranks,
                    reliability=condition["t2i_reliability"],
                    coverages=coverages,
                    num_bootstrap=args.bootstrap_samples,
                    seed=args.seed + 100,
                    selective_rows=selective_rows,
                    bootstrap_rows=bootstrap_selective_rows,
                )

            random_i = make_random_reliability(int(i2t_ranks.numel()), args.seed)
            random_t = make_random_reliability(int(t2i_ranks.numel()), args.seed + 1)

            add_selective_rows(
                dataset=dataset_out,
                direction="i2t",
                encoder=condition["encoder"],
                score=condition["score"],
                ranking_signal="random_order",
                ranks=i2t_ranks,
                reliability=random_i,
                coverages=coverages,
                num_bootstrap=args.bootstrap_samples,
                seed=args.seed + 300,
                selective_rows=selective_rows,
                bootstrap_rows=bootstrap_selective_rows,
            )
            add_selective_rows(
                dataset=dataset_out,
                direction="t2i",
                encoder=condition["encoder"],
                score=condition["score"],
                ranking_signal="random_order",
                ranks=t2i_ranks,
                reliability=random_t,
                coverages=coverages,
                num_bootstrap=args.bootstrap_samples,
                seed=args.seed + 400,
                selective_rows=selective_rows,
                bootstrap_rows=bootstrap_selective_rows,
            )

        datasets_config[dataset_out] = {
            "data": data_arg,
            "split": effective_split,
            "num_images": len(records),
            "num_texts": len(captions),
        }

        kappa_config[dataset_out] = {
            "openclip": {
                "image_reference_norm": open_image_ref,
                "image_reference_norm_source": open_image_ref_source,
                "text_reference_norm": open_text_ref,
                "text_reference_norm_source": open_text_ref_source,
            },
            "vmfclip": {
                "image_reference_norm": vmf_image_ref,
                "image_reference_norm_source": vmf_image_ref_source,
                "text_reference_norm": vmf_text_ref,
                "text_reference_norm_source": vmf_text_ref_source,
            },
        }

        feature_stats_config[dataset_out] = {
            "openclip": {
                "image_norm": tensor_stats(open_image_norm),
                "text_norm": tensor_stats(open_text_norm),
                "image_kappa": tensor_stats(open_image_kappa),
                "text_kappa": tensor_stats(open_text_kappa),
            },
            "vmfclip": {
                "image_norm": tensor_stats(vmf_image_norm),
                "text_norm": tensor_stats(vmf_text_norm),
                "image_kappa": tensor_stats(vmf_image_kappa),
                "text_kappa": tensor_stats(vmf_text_kappa),
            },
        }

    write_csv(
        ablations_root / "standard_retrieval_ablation.csv",
        standard_rows,
        STANDARD_COLUMNS,
    )
    write_csv(
        ablations_root / "selective_retrieval_ablation.csv",
        selective_rows,
        SELECTIVE_COLUMNS,
    )
    write_csv(
        ablations_root / "bootstrap_standard_retrieval.csv",
        bootstrap_standard_rows,
        BOOTSTRAP_COLUMNS,
    )
    write_csv(
        ablations_root / "bootstrap_selective_retrieval.csv",
        bootstrap_selective_rows,
        BOOTSTRAP_COLUMNS,
    )

    if first_dataset_debug is not None:
        debug_root.mkdir(parents=True, exist_ok=True)
        (debug_root / "feature_extraction_check.json").write_text(
            json.dumps(
                first_dataset_debug["feature_extraction_check"],
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (debug_root / "ppk_score_check.json").write_text(
            json.dumps(
                first_dataset_debug["ppk_score_check"],
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    plot_average(
        selective_rows,
        coverages,
        figures_root / "selective_retrieval_ablation_average.pdf",
    )
    plot_by_dataset(
        selective_rows,
        coverages,
        figures_root / "selective_retrieval_ablation_by_dataset.pdf",
    )

    ppk_check = {}
    feat_check = {}
    if first_dataset_debug is not None:
        ppk_check = first_dataset_debug.get("ppk_score_check", {})
        feat_check = first_dataset_debug.get("feature_extraction_check", {})

    config = {
        "models": {
            "openclip_checkpoint": str(openclip_model_path),
            "vmfclip_checkpoint": str(vmf_model_path),
            "openclip_model_name": openclip_model_name,
            "vmf_model_name": vmf_model_name,
            "openclip_source_path": str(openclip_source_path),
            "vmf_source_path": str(vmf_source_path),
        },
        "datasets": datasets_config,
        "evaluation": {
            "c0": args.target_confidence,
            "coverages": coverages,
            "bootstrap_samples": int(args.bootstrap_samples),
            "seed": int(args.seed),
            "ppk_chunk_size": int(args.score_chunk_size),
        },
        "kappa_mapping": kappa_config,
        "feature_stats": feature_stats_config,
        "ppk_score": {
            "implementation": "vmf_ppk_logits from local vMF source; PPK matrix computed as [N_image, N_text]",
            "checked_on_first_dataset": bool(ppk_check),
            "score_shape": ppk_check.get("score_shape"),
            "score_min": ppk_check.get("score_min"),
            "score_max": ppk_check.get("score_max"),
            "score_mean": ppk_check.get("score_mean"),
            "score_std": ppk_check.get("score_std"),
            "has_nan": ppk_check.get("has_nan"),
            "has_inf": ppk_check.get("has_inf"),
        },
        "feature_extraction": {
            "optional_check_performed": feat_check.get("performed"),
            "image_mu_max_abs_diff": feat_check.get("image_mu_max_abs_diff"),
            "text_mu_max_abs_diff": feat_check.get("text_mu_max_abs_diff"),
            "image_norm_max_abs_diff": feat_check.get("image_norm_max_abs_diff"),
            "text_norm_max_abs_diff": feat_check.get("text_norm_max_abs_diff"),
        },
    }

    write_yaml(logs_root / "evaluation_config.yaml", config)

    print(f"Saved standard retrieval ablation to {ablations_root / 'standard_retrieval_ablation.csv'}")
    print(f"Saved selective retrieval ablation to {ablations_root / 'selective_retrieval_ablation.csv'}")
    print(f"Saved bootstrap CSVs to {ablations_root}")
    print(f"Saved plots to {figures_root}")
    print(f"Saved evaluation config to {logs_root / 'evaluation_config.yaml'}")


if __name__ == "__main__":
    main()
'''
python3 table1_ablation.py \
  --openclip-model-path ../logs/openclip_vit_b32_cc3m_baseline_seed0/checkpoints/epoch_30.pt \
  --vmf-model-path ../logs/vmf_clip_vit_b32_cc3m_c03_seed0/checkpoints/epoch_30.pt
'''
