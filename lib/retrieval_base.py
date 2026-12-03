"""Evaluate image-text retrieval for standard CLIP and vMF-CLIP checkpoints."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]


def choose_open_clip_source(model_path: Path, score_type: str) -> Path:
    # The bundled fork serves every checkpoint evaluated here: vMF-CLIP models
    # need its PPK loss, and OpenCLIP baselines share the same ViT-B/32
    # architecture, so their state dicts load identically.
    return REPO_ROOT / "vMF_CLIP" / "src"


def import_open_clip(model_path: Path, score_type: str):
    src_path = choose_open_clip_source(model_path, score_type)
    sys.path.insert(0, str(src_path))
    import vmf_clip as open_clip

    loss_module = importlib.import_module("vmf_clip.loss")
    vmf_ppk_logits = getattr(loss_module, "vmf_ppk_logits", None)
    if vmf_ppk_logits is None:
        vmf_ppk_logits = getattr(loss_module, "ppk_vmf_logits", None)
    if vmf_ppk_logits is None:
        vmf_ppk_logits = local_vmf_ppk_logits
    return open_clip, vmf_ppk_logits


def local_log_vmf_normalizer_approx(kappa: torch.Tensor, dim: int, eps: float = 1e-08) -> torch.Tensor:
    # Large-kappa asymptotic of log C_d(kappa); only a last-resort fallback.
    # The bundled fork's log_c_vmf_approx (open_clip/loss.py) is what the
    # paper's PPK scores use, via import_open_clip / import_open_clip_from_source.
    kappa = torch.clamp(kappa, min=eps)
    return 0.5 * (dim - 1) * (torch.log(kappa) - math.log(2.0 * math.pi)) - kappa


def local_vmf_ppk_logits(
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_kappa: torch.Tensor,
    text_kappa: torch.Tensor,
    logit_scale: torch.Tensor | None = None,
    use_logit_scale: bool = False,
    eps: float = 1e-08,
) -> torch.Tensor:
    orig_dtype = image_mu.dtype
    image_mu = F.normalize(image_mu.float(), dim=-1)
    text_mu = F.normalize(text_mu.float(), dim=-1)
    image_kappa = image_kappa.float().view(-1)
    text_kappa = text_kappa.float().view(-1)
    _, dim = image_mu.shape

    image_eta = image_mu * image_kappa[:, None]
    text_eta = text_mu * text_kappa[:, None]
    r2 = image_kappa.pow(2).view(-1, 1) + text_kappa.pow(2).view(1, -1) + 2.0 * (image_eta @ text_eta.T)
    r = torch.sqrt(torch.clamp(r2, min=eps))

    logits = (
        local_log_vmf_normalizer_approx(image_kappa, dim).view(-1, 1)
        + local_log_vmf_normalizer_approx(text_kappa, dim).view(1, -1)
        - local_log_vmf_normalizer_approx(r, dim)
    )
    if use_logit_scale and logit_scale is not None:
        logits = logits * logit_scale.float()
    return logits.to(orig_dtype)


def norm_to_confidence_from_scaled_norm(norm_scaled: torch.Tensor, target_confidence: float, eps: float = 1e-06) -> torch.Tensor:
    beta = max((1.0 - target_confidence) / target_confidence, eps)
    conf = norm_scaled / (norm_scaled + beta)
    return torch.clamp(conf, min=0.0, max=1.0 - eps)


def confidence_to_kappa(confidence: torch.Tensor, dim: int, eps: float = 1e-06) -> torch.Tensor:
    confidence = torch.clamp(confidence, min=0.0, max=1.0 - eps)
    kappa = confidence * (dim - confidence.pow(2)) / (1.0 - confidence.pow(2))
    return torch.clamp(kappa, min=eps)


def expected_cosine_mean_resultant_length(kappa: torch.Tensor, dim: int, eps: float = 1e-06) -> torch.Tensor:
    kappa = torch.clamp(kappa.float(), min=eps)
    alpha = (dim - 1) / 2.0
    return kappa / (alpha + torch.sqrt(alpha ** 2 + kappa ** 2))


def load_checkpoint_state(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu")
    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    clean_state = OrderedDict()
    for key, value in state.items():
        clean_key = key.removeprefix("module.").removeprefix("model.")
        clean_state[clean_key] = value
    return clean_state, metadata


def load_training_params(model_path: Path) -> dict[str, Any]:
    params_path = model_path.parents[1] / "params.txt"
    if not params_path.exists():
        return {}
    params = {}
    with params_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            params[key.strip()] = value.strip()
    return params


def infer_target_confidence(model_path: Path, metadata: dict[str, Any], cli_value: float | None) -> float | None:
    if cli_value is not None:
        return cli_value
    candidate_keys = ("vmf_target_confidence", "target_confidence")
    for key in candidate_keys:
        value = metadata.get(key)
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value)
            except ValueError:
                continue
    params = load_training_params(model_path)
    for key in candidate_keys:
        value = params.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except ValueError:
            continue
    return None


def infer_model_name(model_path: Path, metadata: dict[str, Any]) -> str:
    for key in ("model_name", "model"):
        value = metadata.get(key)
        if isinstance(value, str) and value:
            return value
    name = metadata.get("name")
    if isinstance(name, str):
        match = re.search("model_(.+?)(?:-lr_|_lr_|-b_|_b_|/|$)", name)
        if match:
            return match.group(1)
    match = re.search("model_(.+?)(?:-lr_|_lr_|-b_|_b_|/|$)", str(model_path))
    if match:
        return match.group(1)
    return "ViT-B-32"


def choose_caption(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("raw", "caption", "text", "sentence"):
            if key in value:
                caption = choose_caption(value[key])
                if caption:
                    return caption
        return None
    if isinstance(value, (list, tuple)):
        return choose_caption(value[0]) if value else None
    return str(value)


def extract_captions(example: dict[str, Any]) -> list[str]:
    for key in ("captions", "caption", "text", "sentences", "sentence", "raw", "alt_text"):
        if key not in example:
            continue
        value = example[key]
        if isinstance(value, dict):
            for nested_key in ("raw", "caption", "text", "sentence"):
                nested = value.get(nested_key)
                if isinstance(nested, list):
                    return [str(x) for x in nested if choose_caption(x)]
            caption = choose_caption(value)
            return [caption] if caption else []
        if isinstance(value, (list, tuple)):
            captions = [choose_caption(x) for x in value]
            return [x for x in captions if x]
        caption = choose_caption(value)
        return [caption] if caption else []
    raise KeyError(f"No caption-like field found. Available columns: {list(example.keys())}")


def extract_image(example: dict[str, Any]) -> Image.Image:
    for key in ("image", "jpg", "img"):
        if key not in example:
            continue
        image = example[key]
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, dict):
            if isinstance(image.get("bytes"), bytes):
                from io import BytesIO

                return Image.open(BytesIO(image["bytes"])).convert("RGB")
            if image.get("path"):
                return Image.open(image["path"]).convert("RGB")
        if isinstance(image, (str, Path)):
            return Image.open(image).convert("RGB")
    for key in ("image_path", "filepath", "path", "filename", "file_name"):
        if key in example and example[key]:
            return Image.open(example[key]).convert("RGB")
    raise KeyError(f"No image-like field found. Available columns: {list(example.keys())}")


def extract_image_id(example: dict[str, Any], fallback: int) -> str:
    for key in ("image_id", "img_id", "id", "filename", "file_name", "filepath", "path"):
        if key in example and example[key] is not None:
            return str(example[key])
    return str(fallback)


def load_local_coco(root: Path, split: str | None) -> list[dict[str, Any]]:
    if split is None:
        available = sorted((root / "annotations").glob("captions_*.json"))
        if len(available) == 1:
            split = available[0].stem.removeprefix("captions_")
    split = split or "val2017"
    annotation_path = root / "annotations" / f"captions_{split}.json"
    image_root = root / split
    if not annotation_path.exists():
        raise FileNotFoundError(f"COCO captions annotation not found: {annotation_path}")
    if not image_root.exists():
        raise FileNotFoundError(f"COCO image directory not found: {image_root}")

    with annotation_path.open("r", encoding="utf-8") as f:
        annotation_data = json.load(f)
    images_by_id = {img["id"]: img["file_name"] for img in annotation_data["images"]}
    captions_by_id = {}
    for ann in annotation_data["annotations"]:
        captions_by_id.setdefault(ann["image_id"], []).append(ann["caption"])

    records = []
    for image_id, captions in captions_by_id.items():
        filename = images_by_id.get(image_id)
        if not filename:
            continue
        image_path = image_root / filename
        if image_path.exists():
            records.append({"image_id": str(image_id), "image": str(image_path), "captions": captions})
    if not records:
        raise RuntimeError(f"No COCO samples found under {root} split={split}")
    return records


def load_arrow_dataset(path: Path):
    try:
        from datasets import Dataset as HFDataset, concatenate_datasets
    except ImportError as exc:
        raise ImportError(
            "Reading Flickr/Hugging Face Arrow data requires the `datasets` package. "
            "Install the project dependencies from requirements.txt."
        ) from exc

    arrow_files = sorted(path.rglob("*.arrow"))
    if not arrow_files:
        raise FileNotFoundError(f"No .arrow files found under {path}")
    datasets = [HFDataset.from_file(str(file)) for file in arrow_files]
    if len(datasets) > 1:
        return concatenate_datasets(datasets)
    return datasets[0]


def default_split_for_data(data: str) -> str | None:
    lowered = data.lower()
    if "flickr" in lowered or "flicker" in lowered:
        return "test"
    if "wit" in lowered:
        return "test"
    return None


def filter_dataset_split(dataset: Any, split: str | None):
    if split is None:
        return dataset
    columns = getattr(dataset, "column_names", None)
    if columns is None or "split" not in columns:
        return dataset
    filtered = dataset.filter(lambda example: str(example["split"]).lower() == split.lower())
    if len(filtered) == 0:
        raise RuntimeError(f"No samples matched split={split!r}. Available split values may differ in this dataset.")
    return filtered


def load_hf_dataset(data: str, split: str | None):
    try:
        from datasets import DatasetDict, load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading Hugging Face datasets requires the `datasets` package. "
            "Install the project dependencies from requirements.txt."
        ) from exc

    split = split or ("test" if "flickr" in data.lower() else "validation")
    loaded = load_dataset(data, split=split, cache_dir=str(REPO_ROOT / "data"), trust_remote_code=True)
    if isinstance(loaded, DatasetDict):
        if split in loaded:
            return loaded[split]
        return loaded[next(iter(loaded.keys()))]
    return loaded


def load_records(data: str, split: str | None) -> list[dict[str, Any]]:
    data_path = Path(data)
    effective_split = split or default_split_for_data(data)
    if data_path.exists():
        if (data_path / "annotations").exists():
            return load_local_coco(data_path, split)
        dataset = load_arrow_dataset(data_path)
        dataset = filter_dataset_split(dataset, effective_split)
    else:
        if data.lower() in {"coco", "mscoco"} and (REPO_ROOT / "data" / "coco").exists():
            return load_local_coco(REPO_ROOT / "data" / "coco", split)
        dataset_name = "nlphuji/flickr30k" if data.lower() in {"flickr", "flicker", "flickr30k"} else data
        dataset = load_hf_dataset(dataset_name, effective_split)

    by_image = OrderedDict()
    for idx, example in enumerate(dataset):
        image_id = extract_image_id(example, idx)
        captions = extract_captions(example)
        if not captions:
            continue
        if image_id not in by_image:
            by_image[image_id] = {"image_id": image_id, "image": example, "captions": []}
        by_image[image_id]["captions"].extend(captions)
    if not by_image:
        raise RuntimeError(f"No image-caption samples found in {data}")
    return list(by_image.values())


class ImageDataset(Dataset):
    def __init__(self, records, preprocess):
        self.records = records
        self.preprocess = preprocess

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_value = self.records[index]["image"]
        if isinstance(image_value, dict):
            image = extract_image(image_value)
        else:
            image = Image.open(image_value).convert("RGB") if isinstance(image_value, (str, Path)) else image_value
        return index, self.preprocess(image)


def image_collate(batch: list[tuple[int, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    indices, images = zip(*batch, strict=True)
    return torch.tensor(indices, dtype=torch.long), torch.stack(list(images))


def get_output_value(output: Any, key: str, tuple_index: int) -> torch.Tensor | None:
    if isinstance(output, dict):
        return output.get(key)
    if isinstance(output, (tuple, list)) and len(output) > tuple_index:
        return output[tuple_index]
    return None


def rho_to_kappa(rho: torch.Tensor, eps: float = 1e-06) -> torch.Tensor:
    return F.softplus(rho.float()) + eps


def get_kappa_value(output: Any, kappa_key: str, rho_key: str, tuple_index: int, kappa_source: str) -> torch.Tensor | None:
    key = rho_key if kappa_source == "rho" else kappa_key
    value = get_output_value(output, key, tuple_index)
    if value is None:
        return None
    if kappa_source == "rho":
        return rho_to_kappa(value)
    return value.float()


def reconstruct_norm_derived_kappa(norm: torch.Tensor, dim: int, target_confidence: float, eps: float = 1e-06) -> torch.Tensor:
    norm = norm.float().view(-1)
    mean_norm = torch.clamp(norm.mean(), min=eps)
    scaled_norm = norm / mean_norm
    confidence = norm_to_confidence_from_scaled_norm(scaled_norm, target_confidence=target_confidence, eps=eps)
    return confidence_to_kappa(confidence, dim=dim, eps=eps)


@torch.no_grad()
def encode_images(
    model: torch.nn.Module,
    records: list[dict[str, Any]],
    preprocess: Any,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    kappa_source: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    loader = DataLoader(
        ImageDataset(records, preprocess),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=image_collate,
        pin_memory=device.type == "cuda",
    )
    mus = []
    kappas = []
    norms = []
    for _, images in tqdm(loader, desc="Encoding images"):
        images = images.to(device, non_blocking=True)
        output = model(image=images)
        mu = get_output_value(output, "image_features", 0)
        kappa = get_kappa_value(output, "image_kappa", "image_rho", 3, kappa_source)
        norm = get_output_value(output, "image_norm", 3)
        if mu is None:
            raise RuntimeError("Model did not return image features.")
        mus.append(F.normalize(mu.float(), dim=-1).cpu())
        if kappa is not None:
            kappas.append(kappa.float().view(-1).cpu())
        if norm is not None:
            norms.append(norm.float().view(-1).cpu())
    return torch.cat(mus), torch.cat(kappas) if kappas else None, torch.cat(norms) if norms else None


@torch.no_grad()
def encode_texts(
    model: torch.nn.Module,
    tokenizer: Any,
    captions: list[str],
    batch_size: int,
    device: torch.device,
    kappa_source: str,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    mus = []
    kappas = []
    norms = []
    for start in tqdm(range(0, len(captions), batch_size), desc="Encoding texts"):
        batch = captions[start:start + batch_size]
        tokens = tokenizer(batch).to(device)
        output = model(text=tokens)
        mu = get_output_value(output, "text_features", 1)
        kappa = get_kappa_value(output, "text_kappa", "text_rho", 4, kappa_source)
        norm = get_output_value(output, "text_norm", 4)
        if mu is None:
            raise RuntimeError("Model did not return text features.")
        mus.append(F.normalize(mu.float(), dim=-1).cpu())
        if kappa is not None:
            kappas.append(kappa.float().view(-1).cpu())
        if norm is not None:
            norms.append(norm.float().view(-1).cpu())
    return torch.cat(mus), torch.cat(kappas) if kappas else None, torch.cat(norms) if norms else None


def build_ground_truth(records: list[dict[str, Any]]) -> tuple[list[str], list[set[int]], torch.Tensor]:
    captions = []
    image_to_text = []
    text_to_image = []
    for image_idx, record in enumerate(records):
        indices = set()
        for caption in record["captions"]:
            indices.add(len(captions))
            captions.append(caption)
            text_to_image.append(image_idx)
        image_to_text.append(indices)
    return captions, image_to_text, torch.tensor(text_to_image, dtype=torch.long)


def compute_score_chunk(
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    score_type: str,
    vmf_ppk_logits: Any,
    image_kappa: torch.Tensor | None,
    text_kappa: torch.Tensor | None,
) -> torch.Tensor:
    if score_type == "cosine":
        return image_mu @ text_mu.T
    if score_type == "expected_cosine":
        if image_kappa is None or text_kappa is None:
            raise ValueError(
                "score-type=expected_cosine requires image_kappa and text_kappa reconstructed from norm-derived confidence."
            )
        dim = image_mu.shape[-1]
        image_scale = expected_cosine_mean_resultant_length(image_kappa, dim)[:, None]
        text_scale = expected_cosine_mean_resultant_length(text_kappa, dim)[None, :]
        return image_scale * (image_mu @ text_mu.T) * text_scale
    if image_kappa is None or text_kappa is None:
        raise ValueError("score-type=vmf requires image_kappa and text_kappa from a vMF checkpoint.")
    return vmf_ppk_logits(image_mu, text_mu, image_kappa, text_kappa).float()


def update_best_correct_scores(
    scores: torch.Tensor,
    correct_sets: list[set[int]],
    offset: int,
    best_scores: torch.Tensor,
) -> None:
    for row_idx, correct in enumerate(correct_sets):
        local_correct = [idx - offset for idx in correct if offset <= idx < offset + scores.shape[1]]
        if not local_correct:
            continue
        best_scores[row_idx] = max(best_scores[row_idx], scores[row_idx, local_correct].max().cpu())


def rank_metrics_from_ranks(ranks: torch.Tensor) -> dict[str, float]:
    ranks = ranks.float()
    return {
        "R@1": float((ranks <= 1).float().mean().item()),
        "R@5": float((ranks <= 5).float().mean().item()),
        "R@10": float((ranks <= 10).float().mean().item()),
        "MRR": float((1.0 / ranks).mean().item()),
        "MedianRank": float(ranks.median().item()),
    }


def tensor_stats(values: torch.Tensor) -> dict[str, float]:
    values = values.float().cpu()
    return {
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "min": float(values.min().item()),
        "max": float(values.max().item()),
        "median": float(values.median().item()),
    }


def quartile_masks(values: torch.Tensor) -> dict[str, torch.Tensor]:
    values = values.float().cpu()
    n = values.numel()
    order = torch.argsort(values, descending=False)
    low_count = int(n * 0.25)
    high_count = int(n * 0.25)
    if n > 1:
        low_count = max(1, low_count)
        high_count = max(1, high_count)
    if low_count + high_count > n:
        high_count = max(0, n - low_count)
    masks = {
        "low": torch.zeros(n, dtype=torch.bool),
        "mid": torch.ones(n, dtype=torch.bool),
        "high": torch.zeros(n, dtype=torch.bool),
    }
    if low_count > 0:
        masks["low"][order[:low_count]] = True
    if high_count > 0:
        masks["high"][order[-high_count:]] = True
    masks["mid"] = ~(masks["low"] | masks["high"])
    return masks


def compute_i2t_metrics(
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_to_text: list[set[int]],
    score_type: str,
    vmf_ppk_logits: Any,
    image_kappa: torch.Tensor | None,
    text_kappa: torch.Tensor | None,
    chunk_size: int,
    return_ranks: bool = False,
) -> dict[str, float] | tuple[dict[str, float], torch.Tensor]:
    best_scores = torch.full((image_mu.shape[0],), -torch.inf, dtype=torch.float32)
    for start in tqdm(range(0, text_mu.shape[0], chunk_size), desc="Finding image->text positives"):
        end = min(start + chunk_size, text_mu.shape[0])
        scores = compute_score_chunk(
            image_mu,
            text_mu[start:end],
            score_type,
            vmf_ppk_logits,
            image_kappa,
            text_kappa[start:end] if text_kappa is not None else None,
        )
        update_best_correct_scores(scores, image_to_text, start, best_scores)

    greater_counts = torch.zeros((image_mu.shape[0],), dtype=torch.long)
    for start in tqdm(range(0, text_mu.shape[0], chunk_size), desc="Ranking image->text"):
        end = min(start + chunk_size, text_mu.shape[0])
        scores = compute_score_chunk(
            image_mu,
            text_mu[start:end],
            score_type,
            vmf_ppk_logits,
            image_kappa,
            text_kappa[start:end] if text_kappa is not None else None,
        )
        greater_counts += (scores.cpu() > best_scores[:, None]).sum(dim=1)
    ranks = greater_counts + 1
    metrics = rank_metrics_from_ranks(ranks)
    if return_ranks:
        return metrics, ranks
    return metrics


def compute_t2i_metrics(
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    text_to_image: torch.Tensor,
    score_type: str,
    vmf_ppk_logits: Any,
    image_kappa: torch.Tensor | None,
    text_kappa: torch.Tensor | None,
    chunk_size: int,
    return_ranks: bool = False,
) -> dict[str, float] | tuple[dict[str, float], torch.Tensor]:
    ranks = []
    for start in tqdm(range(0, text_mu.shape[0], chunk_size), desc="Ranking text->image"):
        end = min(start + chunk_size, text_mu.shape[0])
        scores = compute_score_chunk(
            image_mu,
            text_mu[start:end],
            score_type,
            vmf_ppk_logits,
            image_kappa,
            text_kappa[start:end] if text_kappa is not None else None,
        ).T
        target = text_to_image[start:end]
        target_scores = scores[torch.arange(scores.shape[0]), target]
        ranks.append((scores > target_scores[:, None]).sum(dim=1).cpu() + 1)
    ranks_tensor = torch.cat(ranks)
    metrics = rank_metrics_from_ranks(ranks_tensor)
    if return_ranks:
        return metrics, ranks_tensor
    return metrics


def resolve_dataset_jobs(data: str | None) -> list[tuple[str, str]]:
    """Map a dataset alias (or path) to (data_path, label) evaluation jobs.

    With ``data=None`` returns the paper's three benchmarks. The dataset root
    defaults to ``<repo>/data`` and can be overridden with the
    ``VMF_CLIP_DATA_ROOT`` environment variable.
    """
    import os

    data_root = Path(os.environ.get("VMF_CLIP_DATA_ROOT", REPO_ROOT / "data"))
    canonical = {
        "coco": (str(data_root / "coco"), "coco"),
        "flickr": (str(data_root / "nlphuji___flickr30k"), "flickr"),
        "flickr30k": (str(data_root / "nlphuji___flickr30k"), "flickr"),
        "wit": (str(data_root / "wit"), "wit"),
        "wit-en": (str(data_root / "wit"), "wit"),
        "wit_en": (str(data_root / "wit"), "wit"),
    }
    if data is None:
        return [canonical["coco"], canonical["flickr"], canonical["wit"]]

    if "," in data:
        jobs = []
        for part in data.split(","):
            part = part.strip()
            if part:
                jobs.extend(resolve_dataset_jobs(part))
        return jobs

    normalized = data.strip().lower()
    if normalized in canonical:
        return [canonical[normalized]]

    dataset_path = Path(data)
    if not dataset_path.is_absolute():
        dataset_path = (Path.cwd() / dataset_path).resolve()
    label = dataset_path.name.lower() if dataset_path.name else normalized
    if "flickr" in label:
        dataset_label = "flickr"
    elif "wit" in label:
        dataset_label = "wit"
    elif "coco" in label:
        dataset_label = "coco"
    else:
        dataset_label = dataset_path.stem or "dataset"
    return [(str(dataset_path), dataset_label)]
