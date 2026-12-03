#!/usr/bin/env python3
"""Selective retrieval and norm/PPK ablations for OpenCLIP vs vMF-CLIP.

This script is designed for the AAAI revision experiments:

1. Reproduce standard retrieval for OpenCLIP cosine and vMF-CLIP PPK.
2. Evaluate selective retrieval with query-norm/concentration confidence.
3. Add random and shuffled controls for selective retrieval.
4. Add simple norm-aware cosine baselines evaluated post-hoc.
5. Add fixed-kappa and shuffled-kappa PPK ablations evaluated post-hoc.

Most additions are evaluation-only and do not require re-training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch

import retrieval_base as base
import plot_utils as fd
from norm_analysis import (
    OPENCLIP_SRC,
    VMF_CLIP_SRC as VMF5_SRC,
    default_split_for_data,
    encode_images_with_norm_fallback,
    encode_texts_with_norm_fallback,
    find_model_run_name,
    import_open_clip_from_source,
    resolve_checkpoint_path,
)
from grid_utils import infer_vmf_clip_target_confidences


def infer_vmf5_target_confidence(model_path, metadata, cli_value=None):
    """Shared c0 of a vMF-CLIP checkpoint (thin wrapper over grid_utils)."""
    image_c0, text_c0 = infer_vmf_clip_target_confidences(model_path, metadata, cli_shared=cli_value)
    return image_c0 if image_c0 is not None else text_c0


try:
    from scipy import stats as _scipy_stats
    _SCIPY_OK = True
except ImportError:
    _SCIPY_OK = False

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
SUMMARY_COVERAGES = (1.0, 0.5, 0.2, 0.1)
EPS = 1e-12

MODEL_DISPLAY = {"openclip": "OpenCLIP", "vmf_clip": "vMF-CLIP"}
SIGNAL_DISPLAY = {
    "query_norm": "query norm",
    "query_kappa": "query kappa",
    "shuffled_query_norm": "shuffled norm",
    "shuffled_query_kappa": "shuffled kappa",
    "random_mean": "random",
    "top1_cosine": "top1 cosine",
    "top5_mean_cosine": "top5 mean cosine",
    "cosine_margin": "cosine margin",
    "top1_ppk": "top1 PPK",
    "top5_mean_ppk": "top5 mean PPK",
    "ppk_margin": "PPK margin",
    "norm_plus_margin": "norm + margin",
}

# Main figure curves. Ablation score variants are still written to JSON/CSV,
# but the plot stays focused on the reliability-ranking question.
PLOT_SIGNAL_ORDER = (
    ("openclip", "cosine", "random_mean"),
    ("openclip", "cosine", "shuffled_query_norm"),
    ("openclip", "cosine", "query_norm"),
    ("openclip", "cosine", "cosine_margin"),
    ("vmf_clip", "ppk", "shuffled_query_kappa"),
    ("vmf_clip", "ppk", "query_kappa"),
    ("vmf_clip", "ppk", "ppk_margin"),
    ("vmf_clip", "ppk", "norm_plus_margin"),
)
PLOT_COLOR_MAP = {
    ("openclip", "cosine", "random_mean"): "#999999",
    ("openclip", "cosine", "shuffled_query_norm"): "#bdbdbd",
    ("openclip", "cosine", "query_norm"): "#1f77b4",
    ("openclip", "cosine", "cosine_margin"): "#08306b",
    ("vmf_clip", "ppk", "shuffled_query_kappa"): "#f2b6b6",
    ("vmf_clip", "ppk", "query_kappa"): "#d62728",
    ("vmf_clip", "ppk", "ppk_margin"): "#9467bd",
    ("vmf_clip", "ppk", "norm_plus_margin"): "#2ca02c",
}


ScoreConfig = dict[str, Any]


def compute_bpe_token_lengths(tokenizer: Any, texts: list[str], batch_size: int = 512) -> np.ndarray:
    """BPE token count per text, excluding BOS (49406), EOS (49407), and padding (0)."""
    counts: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        tokens = tokenizer(batch)  # shape [B, context_length]
        for i in range(tokens.shape[0]):
            row = tokens[i].tolist()
            non_pad = sum(1 for t in row if t != 0)
            bos_eos = sum(1 for t in row if t in (49406, 49407))
            counts.append(max(0, non_pad - bos_eos))
    return np.array(counts, dtype=np.float64)


def compute_image_brightness_for_records(
    records: list[dict[str, Any]], resize: int = 32
) -> np.ndarray:
    """Mean pixel brightness (0–1) per unique image (first-occurrence order from records)."""
    try:
        from PIL import Image as _PILImage
    except ImportError:
        return np.array([], dtype=np.float64)
    seen: dict[str, None] = {}
    unique_paths: list[str] = []
    for record in records:
        path = str(record.get("image", "") or record.get("image_path", ""))
        if path and path not in seen:
            seen[path] = None
            unique_paths.append(path)
    brightness: list[float] = []
    for path in unique_paths:
        try:
            img = _PILImage.open(path).convert("RGB").resize((resize, resize))
            brightness.append(float(np.array(img).mean()) / 255.0)
        except Exception:
            brightness.append(float("nan"))
    return np.array(brightness, dtype=np.float64)


def partial_spearman_confound(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[float | None, float | None]:
    """Partial Spearman ρ(x, y | z) and p-value via rank residualization."""
    if not _SCIPY_OK:
        return None, None
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if int(mask.sum()) < 4:
        return None, None
    rx = _scipy_stats.rankdata(x[mask]).astype(np.float64)
    ry = _scipy_stats.rankdata(y[mask]).astype(np.float64)
    rz = _scipy_stats.rankdata(z[mask]).astype(np.float64)

    def residualize(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        beta = float(np.cov(r, c)[0, 1] / (np.var(c) + 1e-12))
        return r - beta * c

    result = _scipy_stats.pearsonr(residualize(rx, rz), residualize(ry, rz))
    return float(result.statistic), float(result.pvalue)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate selective retrieval, random/shuffled controls, and norm-aware ablations."
    )
    parser.add_argument("--openclip-model-path", required=True)
    parser.add_argument("--vmf5-model-path", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--score-chunk-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--openclip-model-name", default=None)
    parser.add_argument("--vmf5-model-name", default=None)
    parser.add_argument("--vmf5-target-confidence", type=float, default=None)
    parser.add_argument(
        "--coverage-values",
        default=",".join(str(value) for value in DEFAULT_COVERAGES),
        help="Descending coverage list, e.g. 1.0,0.9,0.8,0.7,0.5,0.3,0.2,0.1",
    )
    parser.add_argument(
        "--norm-alpha-values",
        default="0.03,0.1,0.3,1.0",
        help="Alpha values for post-hoc norm-aware cosine baselines.",
    )
    parser.add_argument("--random-trials", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output-json", default="results_selective_and_ablation.json")
    parser.add_argument("--query-jsonl", default="results_query_details.jsonl")
    parser.add_argument("--selective-summary-csv", default="results_selective_summary.csv")
    parser.add_argument("--retrieval-summary-csv", default="results_retrieval_score_ablation.csv")
    parser.add_argument("--plot-dir", default="plots_selective_retrieval")
    return parser.parse_args()


def parse_float_list(raw: str) -> list[float]:
    values: list[float] = []
    for item in raw.split(","):
        stripped = item.strip()
        if stripped:
            values.append(float(stripped))
    return values


def parse_coverage_values(raw: str) -> list[float]:
    values = parse_float_list(raw)
    if not values:
        raise ValueError("At least one coverage value is required.")
    for value in values:
        if not 0.0 < value <= 1.0:
            raise ValueError(f"Coverage values must be in (0, 1], got {value}.")
    if any(left < right for left, right in zip(values, values[1:])):
        raise ValueError(f"Coverage values must be in descending order, got {values}.")
    return values


def alpha_tag(alpha: float) -> str:
    return (f"{alpha:g}").replace("-", "m").replace(".", "p")


def make_output_base_dir(openclip_model_path: Path, vmf5_model_path: Path) -> Path:
    return REPO_ROOT / "outputs" / (
        f"retrieval_selective_{find_model_run_name(openclip_model_path)}"
        f"_vs_{find_model_run_name(vmf5_model_path)}"
    )


def resolve_output_path(path_arg: str, output_base_dir: Path) -> Path:
    path = Path(path_arg)
    if path.is_absolute() or len(path.parts) > 1:
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    output_base_dir.mkdir(parents=True, exist_ok=True)
    return output_base_dir / path.name


def reconstruct_norm_derived_kappa_banerjee(norm, dim, target_confidence, eps=1e-6,
                                            reference_norm=None):
    """Table1/ablation-aligned kappa reconstruction.

    Uses the Banerjee (2005) kappa = c(d-c^2)/(1-c^2) with
    beta = reference norm * (1-c0)/c0. When `reference_norm` is given it is
    used directly (e.g. the held-out CC3M mean, the main-paper convention);
    otherwise the mean of the passed norms (per-evaluation-set calibration).
    """
    norm = norm.float().view(-1)
    if reference_norm is not None:
        mean_norm = torch.clamp(torch.as_tensor(float(reference_norm)), min=eps)
    else:
        mean_norm = torch.clamp(norm.mean(), min=eps)
    scaled = norm / mean_norm
    beta = max((1.0 - target_confidence) / target_confidence, eps)
    c = torch.clamp(scaled / (scaled + beta), min=0.0, max=1.0 - eps)
    return c * (dim - c.pow(2)) / (1.0 - c.pow(2))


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


def normalize_positive_mapping(positives: Any) -> list[list[int]]:
    normalized: list[list[int]] = []
    for item in positives:
        if isinstance(item, set):
            normalized.append(sorted(int(index) for index in item))
        elif isinstance(item, torch.Tensor):
            if item.ndim == 0:
                normalized.append([int(item.item())])
            else:
                normalized.append([int(index) for index in item.view(-1).tolist()])
        elif isinstance(item, (list, tuple)):
            normalized.append([int(index) for index in item])
        else:
            normalized.append([int(item)])
    return normalized


def zscore(values: torch.Tensor) -> torch.Tensor:
    tensor = values.detach().float().cpu()
    mean = tensor.mean()
    std = tensor.std(unbiased=False)
    if not torch.isfinite(std) or float(std.item()) == 0.0:
        return torch.zeros_like(tensor)
    return (tensor - mean) / std


def log_norm_zscore(norms: torch.Tensor) -> torch.Tensor:
    return zscore(torch.log(norms.detach().float().cpu().clamp_min(EPS)))


def rank_metrics_from_ranks(ranks: torch.Tensor) -> dict[str, float]:
    metrics = base.rank_metrics_from_ranks(ranks)
    return {
        "R@1": float(metrics["R@1"]),
        "R@5": float(metrics["R@5"]),
        "R@10": float(metrics["R@10"]),
        "MRR": float(metrics["MRR"]),
        "MedianRank": float(metrics["MedianRank"]),
    }


def make_score_configs(model_kind: str, alphas: list[float]) -> list[ScoreConfig]:
    configs: list[ScoreConfig] = [{"name": "cosine", "kind": "cosine"}]
    for alpha in alphas:
        tag = alpha_tag(alpha)
        configs.append({"name": f"cosine_add_log_norm_a{tag}", "kind": "cosine_add_log_norm", "alpha": alpha})
        configs.append({"name": f"cosine_mul_log_norm_a{tag}", "kind": "cosine_mul_log_norm", "alpha": alpha})
    if model_kind == "vmf_clip":
        configs.extend(
            [
                {"name": "ppk", "kind": "ppk"},
                {"name": "ppk_fixed_kappa", "kind": "ppk_fixed_kappa"},
                {"name": "ppk_shuffled_kappa", "kind": "ppk_shuffled_kappa"},
            ]
        )
    return configs


def make_shuffled(values: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    values_cpu = values.detach().float().cpu()
    perm = torch.randperm(values_cpu.numel(), generator=generator)
    return values_cpu[perm]


def maybe_prepare_kappa(
    *,
    score_config: ScoreConfig,
    query_kappa: torch.Tensor | None,
    candidate_kappa: torch.Tensor | None,
    seed: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    kind = score_config["kind"]
    if kind not in {"ppk", "ppk_fixed_kappa", "ppk_shuffled_kappa"}:
        return None, None
    if query_kappa is None or candidate_kappa is None:
        raise ValueError(f"{kind} requires query and candidate kappa tensors.")

    q = query_kappa.detach().float().cpu()
    c = candidate_kappa.detach().float().cpu()
    if kind == "ppk":
        return q, c
    if kind == "ppk_fixed_kappa":
        return torch.full_like(q, float(q.mean().item())), torch.full_like(c, float(c.mean().item()))
    if kind == "ppk_shuffled_kappa":
        return make_shuffled(q, seed), make_shuffled(c, seed + 1000003)
    raise ValueError(f"Unknown PPK score kind: {kind}")


def compute_score_chunk_extended(
    *,
    query_mu_chunk: torch.Tensor,
    candidate_mu: torch.Tensor,
    score_config: ScoreConfig,
    vmf_ppk_logits: Any,
    query_norm_chunk: torch.Tensor,
    candidate_norm: torch.Tensor,
    query_log_norm_z_chunk: torch.Tensor,
    candidate_log_norm_z: torch.Tensor,
    query_kappa_chunk: torch.Tensor | None,
    candidate_kappa: torch.Tensor | None,
) -> torch.Tensor:
    kind = score_config["kind"]
    if kind == "cosine":
        return base.compute_score_chunk(query_mu_chunk, candidate_mu, "cosine", vmf_ppk_logits, None, None).float()

    if kind in {"cosine_add_log_norm", "cosine_mul_log_norm"}:
        cosine = base.compute_score_chunk(query_mu_chunk, candidate_mu, "cosine", vmf_ppk_logits, None, None).float()
        q = query_log_norm_z_chunk.to(cosine.device).view(-1, 1)
        c = candidate_log_norm_z.to(cosine.device).view(1, -1)
        norm_term = q + c
        alpha = float(score_config["alpha"])
        if kind == "cosine_add_log_norm":
            return cosine + alpha * norm_term
        return cosine * torch.exp(alpha * norm_term)

    if kind in {"ppk", "ppk_fixed_kappa", "ppk_shuffled_kappa"}:
        if query_kappa_chunk is None or candidate_kappa is None:
            raise ValueError(f"{kind} requires kappa tensors.")
        return base.compute_score_chunk(
            query_mu_chunk,
            candidate_mu,
            "vmf",
            vmf_ppk_logits,
            query_kappa_chunk,
            candidate_kappa,
        ).float()

    raise ValueError(f"Unknown score kind: {kind}")


def compute_query_details(
    *,
    query_mu: torch.Tensor,
    candidate_mu: torch.Tensor,
    positives: list[list[int]],
    query_norm: torch.Tensor,
    candidate_norm: torch.Tensor,
    score_config: ScoreConfig,
    vmf_ppk_logits: Any,
    query_kappa: torch.Tensor | None,
    candidate_kappa: torch.Tensor | None,
    chunk_size: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    query_count = query_mu.shape[0]
    ranks = torch.empty(query_count, dtype=torch.long)
    top1_scores = torch.empty(query_count, dtype=torch.float32)
    top5_mean_scores = torch.empty(query_count, dtype=torch.float32)
    margins = torch.empty(query_count, dtype=torch.float32)

    prepared_query_kappa, prepared_candidate_kappa = maybe_prepare_kappa(
        score_config=score_config,
        query_kappa=query_kappa,
        candidate_kappa=candidate_kappa,
        seed=seed,
    )
    query_log_norm_z = log_norm_zscore(query_norm)
    candidate_log_norm_z = log_norm_zscore(candidate_norm)

    for start in range(0, query_count, chunk_size):
        stop = min(start + chunk_size, query_count)
        score_chunk = compute_score_chunk_extended(
            query_mu_chunk=query_mu[start:stop],
            candidate_mu=candidate_mu,
            score_config=score_config,
            vmf_ppk_logits=vmf_ppk_logits,
            query_norm_chunk=query_norm[start:stop],
            candidate_norm=candidate_norm,
            query_log_norm_z_chunk=query_log_norm_z[start:stop],
            candidate_log_norm_z=candidate_log_norm_z,
            query_kappa_chunk=None if prepared_query_kappa is None else prepared_query_kappa[start:stop],
            candidate_kappa=prepared_candidate_kappa,
        ).float().cpu()
        topk_count = min(5, score_chunk.shape[1])
        top_values, _ = torch.topk(score_chunk, k=max(2, topk_count), dim=1, largest=True)

        for local_index in range(score_chunk.shape[0]):
            global_index = start + local_index
            candidate_scores = score_chunk[local_index]
            positive_indices = positives[global_index]
            positive_tensor = torch.tensor(positive_indices, dtype=torch.long)
            best_positive = candidate_scores[positive_tensor].max()
            rank = int((candidate_scores > best_positive).sum().item()) + 1
            ranks[global_index] = rank
            top1 = float(top_values[local_index, 0].item())
            top2 = float(top_values[local_index, 1].item()) if top_values.shape[1] > 1 else top1
            top1_scores[global_index] = top1
            top5_mean_scores[global_index] = float(top_values[local_index, :topk_count].mean().item())
            margins[global_index] = top1 - top2

    reciprocal_rank = 1.0 / ranks.float()
    return {
        "query_norm": query_norm.detach().float().cpu(),
        "query_kappa": None if prepared_query_kappa is None else prepared_query_kappa.detach().float().cpu(),
        "top1_score": top1_scores,
        "top5_mean_score": top5_mean_scores,
        "margin": margins,
        "rank": ranks,
        "success@1": (ranks <= 1).to(torch.int64),
        "success@5": (ranks <= 5).to(torch.int64),
        "success@10": (ranks <= 10).to(torch.int64),
        "reciprocal_rank": reciprocal_rank,
    }


def build_confidence_signals(
    *,
    model_kind: str,
    retrieval_score: str,
    details: dict[str, torch.Tensor],
    seed: int,
) -> dict[str, torch.Tensor]:
    """Build deterministic confidence signals.

    Shuffled controls are intentionally not included here as single vectors.
    They are evaluated separately with multiple shuffling trials, analogously
    to the random-selection control, so the reported curves are mean +/- std
    rather than a potentially noisy single permutation.
    """
    query_norm = details["query_norm"]
    signals: dict[str, torch.Tensor] = {"query_norm": query_norm}

    if retrieval_score == "cosine" or retrieval_score.startswith("cosine_"):
        signals.update(
            {
                "top1_cosine": details["top1_score"],
                "top5_mean_cosine": details["top5_mean_score"],
                "cosine_margin": details["margin"],
            }
        )
    else:
        signals.update(
            {
                "top1_ppk": details["top1_score"],
                "top5_mean_ppk": details["top5_mean_score"],
                "ppk_margin": details["margin"],
                "norm_plus_margin": zscore(query_norm) + zscore(details["margin"]),
            }
        )

    if model_kind == "vmf_clip" and details["query_kappa"] is not None:
        signals["query_kappa"] = details["query_kappa"]
    return signals


def stable_int_seed(*items: Any, modulo: int = 1_000_000_000) -> int:
    """Return a deterministic integer seed independent of Python hash randomization."""
    raw = "::".join(str(item) for item in items).encode("utf-8")
    digest = hashlib.md5(raw).hexdigest()
    return int(digest[:12], 16) % modulo

def coverage_result_from_order(
    ranks: torch.Tensor,
    sorted_indices: torch.Tensor,
    coverage_values: list[float],
    confidence: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    total = int(ranks.numel())
    results: list[dict[str, Any]] = []
    for coverage in coverage_values:
        kept = max(1, min(total, int(math.ceil(total * coverage))))
        kept_indices = sorted_indices[:kept]
        kept_ranks = ranks[kept_indices]
        metrics = rank_metrics_from_ranks(kept_ranks)
        threshold = None
        if confidence is not None:
            threshold = float(confidence[kept_indices[-1]].item())
        results.append(
            {
                "coverage": float(coverage),
                "kept": kept,
                "kept_query_count": kept,
                "threshold": threshold,
                "confidence_threshold": threshold,
                "R@1": metrics["R@1"],
                "R@5": metrics["R@5"],
                "R@10": metrics["R@10"],
                "MRR": metrics["MRR"],
                "MedianRank": metrics["MedianRank"],
            }
        )
    return results


def coverage_result_from_ranks(
    ranks: torch.Tensor,
    confidence: torch.Tensor,
    coverage_values: list[float],
) -> list[dict[str, Any]]:
    sorted_indices = torch.argsort(confidence.detach().float().cpu(), descending=True)
    return coverage_result_from_order(ranks.detach().cpu(), sorted_indices, coverage_values, confidence.detach().cpu())


def random_coverage_results(
    ranks: torch.Tensor,
    coverage_values: list[float],
    *,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    ranks_cpu = ranks.detach().cpu()
    total = int(ranks_cpu.numel())
    generator = torch.Generator(device="cpu")
    trial_results: list[list[dict[str, Any]]] = []
    for trial in range(max(1, trials)):
        generator.manual_seed(int(seed) + trial)
        order = torch.randperm(total, generator=generator)
        trial_results.append(coverage_result_from_order(ranks_cpu, order, coverage_values, None))

    averaged: list[dict[str, Any]] = []
    for coverage_index, coverage in enumerate(coverage_values):
        row: dict[str, Any] = {
            "coverage": float(coverage),
            "kept": trial_results[0][coverage_index]["kept"],
            "kept_query_count": trial_results[0][coverage_index]["kept_query_count"],
            "threshold": None,
            "confidence_threshold": None,
        }
        for metric in ("R@1", "R@5", "R@10", "MRR", "MedianRank"):
            values = np.array([float(result[coverage_index][metric]) for result in trial_results], dtype=np.float64)
            row[metric] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=0))
        averaged.append(row)
    return averaged



def shuffled_coverage_results(
    ranks: torch.Tensor,
    confidence: torch.Tensor,
    coverage_values: list[float],
    *,
    trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Average selective retrieval over multiple shuffled confidence vectors.

    This is the matched control for query_norm/query_kappa.  It preserves the
    marginal distribution of the confidence signal but destroys the instance-
    level assignment.  Reporting mean +/- std avoids over-interpreting a single
    lucky or unlucky shuffle.
    """
    ranks_cpu = ranks.detach().cpu()
    confidence_cpu = confidence.detach().float().cpu()
    total = int(ranks_cpu.numel())
    trial_results: list[list[dict[str, Any]]] = []
    for trial in range(max(1, trials)):
        shuffled_confidence = make_shuffled(confidence_cpu, int(seed) + trial)
        order = torch.argsort(shuffled_confidence, descending=True)
        trial_results.append(coverage_result_from_order(ranks_cpu, order, coverage_values, None))

    averaged: list[dict[str, Any]] = []
    for coverage_index, coverage in enumerate(coverage_values):
        row: dict[str, Any] = {
            "coverage": float(coverage),
            "kept": trial_results[0][coverage_index]["kept"],
            "kept_query_count": trial_results[0][coverage_index]["kept_query_count"],
            "threshold": None,
            "confidence_threshold": None,
        }
        for metric in ("R@1", "R@5", "R@10", "MRR", "MedianRank"):
            values = np.array([float(result[coverage_index][metric]) for result in trial_results], dtype=np.float64)
            row[metric] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=0))
        averaged.append(row)
    return averaged

def compute_selective_auc(coverage_results: list[dict[str, Any]]) -> dict[str, float]:
    ordered = sorted(coverage_results, key=lambda item: float(item["coverage"]))
    coverage = np.array([float(item["coverage"]) for item in ordered], dtype=np.float64)
    aucs: dict[str, float] = {}
    for metric in ("R@1", "R@5", "R@10", "MRR"):
        values = np.array([float(item[metric]) for item in ordered], dtype=np.float64)
        aucs[metric] = float(np.trapezoid(values, coverage))
    return aucs


def maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value


def build_query_rows(
    *,
    dataset: str,
    direction: str,
    model_kind: str,
    retrieval_score: str,
    details: dict[str, torch.Tensor],
    signals: dict[str, torch.Tensor],
) -> list[dict[str, Any]]:
    count = int(details["rank"].numel())
    rows: list[dict[str, Any]] = []
    for index in range(count):
        row = {
            "dataset": dataset,
            "direction": direction,
            "model": model_kind,
            "retrieval_score": retrieval_score,
            "query_id": index,
            "query_norm": maybe_float(details["query_norm"][index].item()),
            "query_kappa": None if details["query_kappa"] is None else maybe_float(details["query_kappa"][index].item()),
            "top1_score": maybe_float(details["top1_score"][index].item()),
            "top5_mean_score": maybe_float(details["top5_mean_score"][index].item()),
            "margin": maybe_float(details["margin"][index].item()),
            "rank": int(details["rank"][index].item()),
            "success@1": int(details["success@1"][index].item()),
            "success@5": int(details["success@5"][index].item()),
            "success@10": int(details["success@10"][index].item()),
            "reciprocal_rank": maybe_float(details["reciprocal_rank"][index].item()),
        }
        for signal_name, values in signals.items():
            row[signal_name] = maybe_float(values[index].item())
        rows.append(row)
    return rows


def evaluate_model_on_dataset(
    *,
    model_kind: str,
    source_path: Path,
    model_path: Path,
    model_name_cli: str | None,
    args: argparse.Namespace,
    target_confidence: float | None,
    score_configs: list[ScoreConfig],
) -> dict[str, Any]:
    device = torch.device(args.device)
    model, tokenizer, preprocess, vmf_ppk_logits, metadata, model_name = load_model(
        source_path,
        model_path,
        model_name_cli,
        device,
    )
    datasets: dict[str, Any] = {}
    need_kappa = any(config["kind"] in {"ppk", "ppk_fixed_kappa", "ppk_shuffled_kappa"} for config in score_configs)

    for data_arg, dataset_label in base.resolve_dataset_jobs(args.data):
        effective_split = args.split or default_split_for_data(data_arg)
        records = base.load_records(data_arg, effective_split)
        if args.max_samples is not None:
            records = records[: args.max_samples]
        captions, image_to_text, text_to_image = base.build_ground_truth(records)

        image_mu, image_kappa, image_norm = encode_images_with_norm_fallback(
            model, records, preprocess, args.batch_size, args.num_workers, device, need_kappa
        )
        text_batch_size = args.text_batch_size or args.batch_size
        text_mu, text_kappa, text_norm = encode_texts_with_norm_fallback(
            model, tokenizer, captions, text_batch_size, device, need_kappa
        )

        if need_kappa and image_kappa is None and text_kappa is None and target_confidence is not None:
            dim = image_mu.shape[-1]
            # Banerjee kappa (Table1/training-aligned); was base.reconstruct_norm_derived_kappa
            # (simplified pyc formula). Beta unchanged (eval-set mean norm * (1-c0)/c0).
            image_kappa = reconstruct_norm_derived_kappa_banerjee(image_norm, dim, target_confidence)
            text_kappa = reconstruct_norm_derived_kappa_banerjee(text_norm, dim, target_confidence)
        if need_kappa and (image_kappa is None or text_kappa is None):
            raise ValueError("PPK retrieval requires kappas or target-confidence reconstruction.")

        score_variants: dict[str, Any] = {}
        for score_index, score_config in enumerate(score_configs):
            seed_base = int(args.random_seed) + 1009 * score_index
            i2t_details = compute_query_details(
                query_mu=image_mu,
                candidate_mu=text_mu,
                positives=normalize_positive_mapping(image_to_text),
                query_norm=image_norm,
                candidate_norm=text_norm,
                score_config=score_config,
                vmf_ppk_logits=vmf_ppk_logits,
                query_kappa=image_kappa,
                candidate_kappa=text_kappa,
                chunk_size=args.score_chunk_size,
                seed=seed_base + 11,
            )
            t2i_details = compute_query_details(
                query_mu=text_mu,
                candidate_mu=image_mu,
                positives=normalize_positive_mapping(text_to_image),
                query_norm=text_norm,
                candidate_norm=image_norm,
                score_config=score_config,
                vmf_ppk_logits=vmf_ppk_logits,
                query_kappa=text_kappa,
                candidate_kappa=image_kappa,
                chunk_size=args.score_chunk_size,
                seed=seed_base + 23,
            )
            score_variants[score_config["name"]] = {
                "score_config": score_config,
                "directions": {"i2t": i2t_details, "t2i": t2i_details},
            }

        text_token_counts = compute_bpe_token_lengths(tokenizer, captions)
        image_brightness = compute_image_brightness_for_records(records)

        datasets[dataset_label] = {
            "dataset": dataset_label,
            "source": data_arg,
            "split": effective_split,
            "model_name": model_name,
            "checkpoint_metadata_keys": sorted(metadata.keys())[:32],
            "score_variants": score_variants,
            "_text_token_counts": text_token_counts,
            "_image_brightness": image_brightness,
        }
    return datasets


def write_query_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def select_coverage_value(
    coverage_results: list[dict[str, Any]],
    target_coverage: float,
    metric_name: str,
) -> float | None:
    for row in coverage_results:
        if abs(float(row["coverage"]) - target_coverage) < 1e-9:
            return maybe_float(row.get(metric_name))
    return None


def build_selective_summary_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in results:
        coverage_results = item["coverage_results"]
        row = {
            "dataset": item["dataset"],
            "direction": item["direction"],
            "model": item["model"],
            "retrieval_score": item["retrieval_score"],
            "confidence_signal": item["confidence_signal"],
            "trials": item.get("random_trials", item.get("shuffled_trials", None)),
            "sAUC@1": maybe_float(item["selective_auc"]["R@1"]),
            "sAUC@5": maybe_float(item["selective_auc"]["R@5"]),
            "sAUC@10": maybe_float(item["selective_auc"]["R@10"]),
            "sAUC_MRR": maybe_float(item["selective_auc"]["MRR"]),
        }
        for coverage in SUMMARY_COVERAGES:
            tag = int(round(coverage * 100))
            for metric in ("R@1", "R@5", "R@10", "MRR"):
                row[f"{metric}@{tag}%"] = select_coverage_value(coverage_results, coverage, metric)
                row[f"{metric}@{tag}%_std"] = select_coverage_value(coverage_results, coverage, f"{metric}_std")
        rows.append(row)
    return rows

def build_retrieval_summary_rows(results_by_model: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_kind, model_results in results_by_model.items():
        for dataset, dataset_payload in model_results.items():
            for retrieval_score, score_payload in dataset_payload["score_variants"].items():
                for direction, details in score_payload["directions"].items():
                    metrics = rank_metrics_from_ranks(details["rank"])
                    rows.append(
                        {
                            "dataset": dataset,
                            "direction": direction,
                            "model": model_kind,
                            "retrieval_score": retrieval_score,
                            "R@1": metrics["R@1"],
                            "R@5": metrics["R@5"],
                            "R@10": metrics["R@10"],
                            "MRR": metrics["MRR"],
                            "MedianRank": metrics["MedianRank"],
                        }
                    )
    return rows


def plot_selective_curves(
    plot_dir: Path,
    results: list[dict[str, Any]],
) -> list[str]:
    saved: list[str] = []
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in results:
        grouped.setdefault((item["dataset"], item["direction"]), []).append(item)

    for (dataset, direction), items in sorted(grouped.items()):
        series: list[dict[str, Any]] = []
        for model_kind, retrieval_score, signal_name in PLOT_SIGNAL_ORDER:
            match = next(
                (
                    item for item in items
                    if item["model"] == model_kind
                    and item["retrieval_score"] == retrieval_score
                    and item["confidence_signal"] == signal_name
                ),
                None,
            )
            if match is None:
                continue
            coverage_results = sorted(match["coverage_results"], key=lambda row: float(row["coverage"]))
            series.append(
                {
                    "label": f"{MODEL_DISPLAY[model_kind]} {SIGNAL_DISPLAY[signal_name]}",
                    "color": PLOT_COLOR_MAP[(model_kind, retrieval_score, signal_name)],
                    "x": [float(row["coverage"]) for row in coverage_results],
                    "y": [float(row["R@10"]) for row in coverage_results],
                }
            )
        if not series:
            continue
        y_max = max(max(item["y"]) for item in series)
        path = plot_dir / f"{dataset}_{direction}_selective_retrieval_r10.svg"
        saved.append(
            fd.svg_line_plot(
                title=f"Selective Retrieval on {fd.DATASET_DISPLAY.get(dataset, dataset)} {direction}",
                xlabel="Coverage",
                ylabel="Recall@10",
                series=series,
                x_ticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                y_min=0.0,
                y_max=max(1.0, y_max),
                path=path,
            )
        )
    return saved


def main() -> None:
    args = parse_args()
    coverage_values = parse_coverage_values(args.coverage_values)
    norm_alphas = parse_float_list(args.norm_alpha_values)

    openclip_model_path = resolve_checkpoint_path(args.openclip_model_path)
    vmf5_model_path = resolve_checkpoint_path(args.vmf5_model_path)
    output_base_dir = make_output_base_dir(openclip_model_path, vmf5_model_path)
    output_json_path = resolve_output_path(args.output_json, output_base_dir)
    query_jsonl_path = resolve_output_path(args.query_jsonl, output_base_dir)
    selective_summary_csv_path = resolve_output_path(args.selective_summary_csv, output_base_dir)
    retrieval_summary_csv_path = resolve_output_path(args.retrieval_summary_csv, output_base_dir)
    plot_dir = resolve_output_path(args.plot_dir, output_base_dir)

    _, vmf5_metadata = base.load_checkpoint_state(vmf5_model_path)
    vmf5_target_confidence = infer_vmf5_target_confidence(
        vmf5_model_path, vmf5_metadata, args.vmf5_target_confidence
    )

    score_configs_openclip = make_score_configs("openclip", norm_alphas)
    score_configs_vmf = make_score_configs("vmf_clip", norm_alphas)

    openclip_datasets = evaluate_model_on_dataset(
        model_kind="openclip",
        source_path=OPENCLIP_SRC,
        model_path=openclip_model_path,
        model_name_cli=args.openclip_model_name,
        args=args,
        target_confidence=None,
        score_configs=score_configs_openclip,
    )
    vmf5_datasets = evaluate_model_on_dataset(
        model_kind="vmf_clip",
        source_path=VMF5_SRC,
        model_path=vmf5_model_path,
        model_name_cli=args.vmf5_model_name,
        args=args,
        target_confidence=vmf5_target_confidence,
        score_configs=score_configs_vmf,
    )

    results_by_model = {"openclip": openclip_datasets, "vmf_clip": vmf5_datasets}
    all_query_rows: list[dict[str, Any]] = []
    aggregate_results: list[dict[str, Any]] = []

    for model_kind, model_results in results_by_model.items():
        for dataset, dataset_payload in model_results.items():
            for retrieval_score, score_payload in dataset_payload["score_variants"].items():
                for direction, details in score_payload["directions"].items():
                    signal_seed = int(args.random_seed) + stable_int_seed(model_kind, dataset, retrieval_score, direction)
                    signals = build_confidence_signals(
                        model_kind=model_kind,
                        retrieval_score=retrieval_score,
                        details=details,
                        seed=signal_seed,
                    )
                    all_query_rows.extend(
                        build_query_rows(
                            dataset=dataset,
                            direction=direction,
                            model_kind=model_kind,
                            retrieval_score=retrieval_score,
                            details=details,
                            signals=signals,
                        )
                    )
                    for signal_name, confidence in signals.items():
                        coverage_results = coverage_result_from_ranks(details["rank"], confidence, coverage_values)
                        aggregate_results.append(
                            {
                                "dataset": dataset,
                                "direction": direction,
                                "model": model_kind,
                                "retrieval_score": retrieval_score,
                                "confidence_signal": signal_name,
                                "coverage_results": coverage_results,
                                "selective_auc": compute_selective_auc(coverage_results),
                            }
                        )

                    # Multi-trial shuffled controls for query-side signals.
                    # These preserve the confidence distribution but destroy
                    # instance-level assignment, directly testing whether norm
                    # or kappa is meaningful for each query.
                    shuffled_sources = [("shuffled_query_norm", "query_norm")]
                    if "query_kappa" in signals:
                        shuffled_sources.append(("shuffled_query_kappa", "query_kappa"))
                    for shuffle_offset, (shuffled_name, source_name) in enumerate(shuffled_sources):
                        shuffled_results = shuffled_coverage_results(
                            details["rank"],
                            signals[source_name],
                            coverage_values,
                            trials=args.random_trials,
                            seed=signal_seed + 300007 + 1009 * shuffle_offset,
                        )
                        aggregate_results.append(
                            {
                                "dataset": dataset,
                                "direction": direction,
                                "model": model_kind,
                                "retrieval_score": retrieval_score,
                                "confidence_signal": shuffled_name,
                                "coverage_results": shuffled_results,
                                "selective_auc": compute_selective_auc(shuffled_results),
                                "shuffled_trials": int(args.random_trials),
                                "shuffled_source": source_name,
                            }
                        )

                    random_results = random_coverage_results(
                        details["rank"],
                        coverage_values,
                        trials=args.random_trials,
                        seed=signal_seed + 200003,
                    )
                    aggregate_results.append(
                        {
                            "dataset": dataset,
                            "direction": direction,
                            "model": model_kind,
                            "retrieval_score": retrieval_score,
                            "confidence_signal": "random_mean",
                            "coverage_results": random_results,
                            "selective_auc": compute_selective_auc(random_results),
                            "random_trials": int(args.random_trials),
                        }
                    )

    # ------------------------------------------------------------------
    # Confound analysis: partial ρ(norm, RR | token_count or brightness)
    # ------------------------------------------------------------------
    confound_rows: list[dict[str, Any]] = []
    for model_kind, model_results in results_by_model.items():
        for dataset, dataset_payload in model_results.items():
            text_token_counts = dataset_payload.get("_text_token_counts", np.array([]))
            image_brightness = dataset_payload.get("_image_brightness", np.array([]))
            for score_name, score_payload in dataset_payload["score_variants"].items():
                for direction, details in score_payload["directions"].items():
                    norm_arr = details["query_norm"].numpy().astype(np.float64)
                    rr_arr = details["reciprocal_rank"].numpy().astype(np.float64)

                    if direction == "t2i" and len(text_token_counts) == len(norm_arr):
                        confound_arr = text_token_counts
                        confound_name = "token_count"
                    elif direction == "i2t" and len(image_brightness) == len(norm_arr):
                        confound_arr = image_brightness
                        confound_name = "brightness"
                    else:
                        confound_arr = np.array([])
                        confound_name = "n/a"

                    if _SCIPY_OK and len(norm_arr) >= 4:
                        full_rr = _scipy_stats.spearmanr(norm_arr, rr_arr)
                        full_rho = float(full_rr.statistic)
                        full_p = float(full_rr.pvalue)
                    else:
                        full_rho, full_p = None, None

                    if len(confound_arr) == len(norm_arr):
                        partial_rho, partial_p = partial_spearman_confound(norm_arr, rr_arr, confound_arr)
                    else:
                        partial_rho, partial_p = None, None

                    row: dict[str, Any] = {
                        "model": model_kind,
                        "dataset": dataset,
                        "score": score_name,
                        "direction": direction,
                        "confound": confound_name,
                        "n": len(norm_arr),
                        "full_spearman_norm_rr": full_rho,
                        "full_spearman_p": full_p,
                        "partial_spearman_norm_rr_given_confound": partial_rho,
                        "partial_spearman_p": partial_p,
                    }
                    confound_rows.append(row)

    print("\n--- Selective Retrieval Confound Analysis: ρ(norm, RR | confound) ---")
    print(f"{'model':<12} {'dataset':<12} {'score':<10} {'dir':<4} {'confound':<14} "
          f"{'full_ρ':>8} {'p':>9} {'partial_ρ':>10} {'p':>9}")
    print("-" * 92)
    for r in confound_rows:
        def _fp(v: Any) -> str:
            return f"{v:.4f}" if v is not None and math.isfinite(float(v)) else "nan"
        def _fpe(v: Any) -> str:
            return f"{v:.2e}" if v is not None and math.isfinite(float(v)) else "nan"
        print(
            f"{r['model']:<12} {r['dataset']:<12} {r['score']:<10} {r['direction']:<4} "
            f"{r['confound']:<14} {_fp(r['full_spearman_norm_rr']):>8} {_fpe(r['full_spearman_p']):>9} "
            f"{_fp(r['partial_spearman_norm_rr_given_confound']):>10} {_fpe(r['partial_spearman_p']):>9}"
        )

    confound_csv_path = output_base_dir / "results_confound_analysis.csv"
    confound_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with confound_csv_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["model", "dataset", "score", "direction", "confound", "n",
                      "full_spearman_norm_rr", "full_spearman_p",
                      "partial_spearman_norm_rr_given_confound", "partial_spearman_p"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(confound_rows)
    print(f"\nSaved confound analysis -> {confound_csv_path}")

    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = plot_selective_curves(plot_dir, aggregate_results)
    selective_summary_rows = build_selective_summary_rows(aggregate_results)
    retrieval_summary_rows = build_retrieval_summary_rows(results_by_model)

    output_payload = {
        "openclip_model_path": str(openclip_model_path),
        "vmf5_model_path": str(vmf5_model_path),
        "confound_analysis": confound_rows,
        "vmf5_target_confidence": vmf5_target_confidence,
        "coverage_values": coverage_values,
        "norm_alpha_values": norm_alphas,
        "random_trials": int(args.random_trials),
        "query_details_jsonl": str(query_jsonl_path),
        "selective_summary_csv": str(selective_summary_csv_path),
        "retrieval_summary_csv": str(retrieval_summary_csv_path),
        "plot_dir": str(plot_dir),
        "plot_paths": plot_paths,
        "results": aggregate_results,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    selective_fieldnames = [
        "dataset",
        "direction",
        "model",
        "retrieval_score",
        "confidence_signal",
        "trials",
        "R@1@100%",
        "R@1@100%_std",
        "R@5@100%",
        "R@5@100%_std",
        "R@10@100%",
        "R@10@100%_std",
        "MRR@100%",
        "MRR@100%_std",
        "R@1@50%",
        "R@1@50%_std",
        "R@5@50%",
        "R@5@50%_std",
        "R@10@50%",
        "R@10@50%_std",
        "MRR@50%",
        "MRR@50%_std",
        "R@1@20%",
        "R@1@20%_std",
        "R@5@20%",
        "R@5@20%_std",
        "R@10@20%",
        "R@10@20%_std",
        "MRR@20%",
        "MRR@20%_std",
        "R@1@10%",
        "R@1@10%_std",
        "R@5@10%",
        "R@5@10%_std",
        "R@10@10%",
        "R@10@10%_std",
        "MRR@10%",
        "MRR@10%_std",
        "sAUC@1",
        "sAUC@5",
        "sAUC@10",
        "sAUC_MRR",
    ]
    retrieval_fieldnames = [
        "dataset",
        "direction",
        "model",
        "retrieval_score",
        "R@1",
        "R@5",
        "R@10",
        "MRR",
        "MedianRank",
    ]

    write_query_jsonl(query_jsonl_path, all_query_rows)
    write_csv(selective_summary_csv_path, selective_summary_rows, selective_fieldnames)
    write_csv(retrieval_summary_csv_path, retrieval_summary_rows, retrieval_fieldnames)

    print(f"Saved JSON to {output_json_path}")
    print(f"Saved query-level JSONL to {query_jsonl_path}")
    print(f"Saved selective summary CSV to {selective_summary_csv_path}")
    print(f"Saved retrieval score ablation CSV to {retrieval_summary_csv_path}")
    print(f"Saved {len(plot_paths)} plot(s) under {plot_dir}")


if __name__ == "__main__":
    main()

'''
Example:
python3 evaluate_retrieval_openclip_vmf5_selective_retrieval.py \
  --openclip-model-path ../open_clip/open_clip-main/logs/Open_CLIP/checkpoints/epoch_30.pt \
  --vmf5-model-path ../open_clip_vMF_5/logs/vmf5_c03/checkpoints/epoch_30.pt \
  --coverage-values 1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1 \
  --norm-alpha-values 0.03,0.1,0.3,1.0 \
  --random-trials 20
'''

