#!/usr/bin/env python3
"""Table 2 benchmark: top-1 confidence under cosine and native PPK retrieval.

This script reports retrieval metrics and confidence AUROC in separate CSVs.
The main block uses deterministic cosine top-1 for every encoder. vMF-CLIP
additionally reports native PPK retrieval, with confidence evaluated against
the correctness of that PPK top-1 result.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

import retrieval_base as base
import rfunc
import table1_ablation as ab
from norm_analysis import OPENCLIP_SRC, VMF_CLIP_SRC, default_split_for_data
from table2_confidence_core import (
    adversarial_linear_confidence,
    adversarial_pgd_confidence,
    binary_auroc,
    cosine_top1_details,
    cosine_top1_indices,
    load_probvlm_adapter,
    norm_probe_oof,
    pair_phi,
    probvlm_uncertainty,
    retrieval_metrics,
    score_top1_details,
    top1_vote_consistency,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "table2_confidence_angle"


def shuffle_control(values, seed=12345):
    """Permute a per-query signal across queries (decorrelates it from the query)."""
    v = torch.as_tensor(values).detach().float().cpu()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(v.numel(), generator=g)
    return v[perm]


def shuf_both_pair_eta_approx(query_kappa, candidate_kappa, top1_cosine, dim):
    """Table 3 null control for the implementation-consistent sensitivity."""
    kq_s = shuffle_control(query_kappa, seed=12345)
    kc_s = shuffle_control(candidate_kappa, seed=67890)
    return pair_eta_approx(kq_s, kc_s, top1_cosine, dim)


def pair_rho(query_kappa, candidate_kappa, top1_cosine):
    kq = query_kappa.detach().double().cpu()
    kc = candidate_kappa.detach().double().cpu()
    cos = torch.as_tensor(top1_cosine, dtype=torch.float64).detach().cpu().reshape(-1)
    rho_sq = kq ** 2 + kc ** 2 + 2.0 * kq * kc * cos
    rho = torch.sqrt(torch.clamp(rho_sq, min=1e-6))
    return kq, kc, rho


def pair_eta_approx(query_kappa, candidate_kappa, top1_cosine, dim):
    """Sensitivity of the approximate PPK score optimized by the model (Eq. 8)."""
    kq, kc, rho = pair_rho(query_kappa, candidate_kappa, top1_cosine)
    alpha = (float(dim) - 1.0) / 2.0
    return (kq * kc) / (alpha + torch.sqrt(alpha ** 2 + rho ** 2))


def pair_eta_exact(query_kappa, candidate_kappa, top1_cosine, resultant_ratio):
    """Sensitivity of the exact vMF PPK, retained only as a diagnostic."""
    kq, kc, rho = pair_rho(query_kappa, candidate_kappa, top1_cosine)
    r_value = torch.as_tensor(resultant_ratio(rho.numpy()), dtype=torch.float64)
    return (kq * kc / rho) * r_value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openclip-model-path", action="append", required=True)
    parser.add_argument("--vmf-model-path", action="append", required=True)
    parser.add_argument(
        "--probvlm-adapter-path", action="append", default=[],
        help="One adapter per OpenCLIP path, in the same order.",
    )
    parser.add_argument("--openclip-model-name", default=None)
    parser.add_argument("--vmf-model-name", default=None)
    parser.add_argument("--openclip-source-path", default=str(OPENCLIP_SRC))
    parser.add_argument("--vmf-source-path", default=str(VMF_CLIP_SRC))
    parser.add_argument("--data", default=None, help="coco,flickr,wit; default runs all three.")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--score-chunk-size", type=int, default=512)
    parser.add_argument("--target-confidence", type=float, default=0.3)
    parser.add_argument(
        "--skip-ppk", action="store_true",
        help="Skip the native PPK retrieval/confidence block for vMF-CLIP.",
    )
    parser.add_argument("--probe-folds", type=int, default=5)
    parser.add_argument("--probe-seed", type=int, default=12345)
    parser.add_argument("--mcd-passes", type=int, default=50)
    parser.add_argument("--mcd-dropout", type=float, default=0.2)
    parser.add_argument("--skip-mcd", action="store_true")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--adversarial", choices=("linear", "pgd", "both", "none"), default="linear")
    parser.add_argument("--adversarial-step-size", type=float, default=0.025)
    parser.add_argument("--adversarial-max-iter", type=int, default=50)
    parser.add_argument("--probvlm-mc-passes", type=int, default=15)
    parser.add_argument("--probvlm-dropout", type=float, default=0.3)
    parser.add_argument("--probvlm-batch-size", type=int, default=1024)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def normalize_positives(values: Any) -> list[list[int]]:
    output = []
    for value in values:
        if isinstance(value, torch.Tensor):
            output.append([int(item) for item in value.reshape(-1).tolist()])
        elif isinstance(value, (set, list, tuple)):
            output.append(sorted(int(item) for item in value))
        else:
            output.append([int(value)])
    return output


def safe_name(path: Path) -> str:
    run_name = path.parents[1].name if path.parent.name == "checkpoints" else path.stem
    value = f"{run_name}_{path.stem}"
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def checkpoint_cache_key(path: Path) -> str:
    stat = path.stat()
    identity = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return f"{safe_name(path)}_{hashlib.sha1(identity.encode()).hexdigest()[:10]}"


def cache_path(cache_dir: Path, model_path: Path, dataset: str, max_samples: int | None) -> Path:
    sample_tag = "all" if max_samples is None else str(max_samples)
    return cache_dir / f"{checkpoint_cache_key(model_path)}_{dataset}_{sample_tag}.pt"


def load_or_encode(
    model: torch.nn.Module,
    tokenizer: Any,
    preprocess: Any,
    records: list[dict[str, Any]],
    captions: list[str],
    model_path: Path,
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    path = cache_path(Path(args.cache_dir), model_path, dataset, args.max_samples)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        required = {"image_mu", "text_mu", "image_norm", "text_norm"}
        if required.issubset(payload):
            return payload
    _, image_mu, image_norm = ab.encode_raw_image_features(
        model, records, preprocess, args.batch_size, args.num_workers, device
    )
    _, text_mu, text_norm = ab.encode_raw_text_features(
        model, tokenizer, captions, args.text_batch_size or args.batch_size, device
    )
    payload = {
        "image_mu": image_mu,
        "text_mu": text_mu,
        "image_norm": image_norm,
        "text_norm": text_norm,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return payload


def model_logit_scale(model: torch.nn.Module) -> float:
    value = getattr(model, "logit_scale", None)
    if value is None:
        return 1.0
    return float(value.detach().float().exp().clamp(max=100.0).cpu())


def ppk_top1_details(
    vmf_ppk_logits: Any,
    image_mu: torch.Tensor,
    text_mu: torch.Tensor,
    image_kappa: torch.Tensor,
    text_kappa: torch.Tensor,
    positives: list[list[int]],
    image_norm: torch.Tensor,
    text_norm: torch.Tensor,
    *,
    direction: str,
    chunk_size: int,
) -> dict[str, torch.Tensor]:
    """Compute native PPK top-1 details without materializing the full matrix."""
    image_kappa = image_kappa.to(image_mu.device)
    text_kappa = text_kappa.to(text_mu.device)
    if direction == "i2t":
        return score_top1_details(
            lambda start, stop: vmf_ppk_logits(
                image_mu[start:stop], text_mu,
                image_kappa[start:stop], text_kappa,
            ),
            query_count=image_mu.shape[0],
            candidate_count=text_mu.shape[0],
            positives=positives,
            query_norm=image_norm,
            candidate_norm=text_norm,
            chunk_size=chunk_size,
        )
    if direction == "t2i":
        return score_top1_details(
            lambda start, stop: vmf_ppk_logits(
                image_mu, text_mu[start:stop],
                image_kappa, text_kappa[start:stop],
            ).T,
            query_count=text_mu.shape[0],
            candidate_count=image_mu.shape[0],
            positives=positives,
            query_norm=text_norm,
            candidate_norm=image_norm,
            chunk_size=chunk_size,
        )
    raise ValueError(f"Unsupported retrieval direction: {direction!r}")


def enable_mc_dropout(model: torch.nn.Module, probability: float) -> int:
    """Keep deterministic layers in eval mode and activate attention/dropout only."""
    model.eval()
    activated = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = probability
            module.train()
            activated += 1
        elif isinstance(module, nn.MultiheadAttention):
            module.dropout = probability
            module.train()
            activated += 1
    if activated == 0:
        raise RuntimeError("No dropout-capable modules were found for MC Dropout.")
    return activated


def stochastic_top1_votes(
    model: torch.nn.Module,
    tokenizer: Any,
    preprocess: Any,
    records: list[dict[str, Any]],
    captions: list[str],
    model_path: Path,
    dataset: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    sample_tag = "all" if args.max_samples is None else str(args.max_samples)
    dropout_tag = str(args.mcd_dropout).replace(".", "p")
    vote_path = Path(args.cache_dir) / (
        f"{checkpoint_cache_key(model_path)}_{dataset}_{sample_tag}_"
        f"mcd{args.mcd_passes}_drop{dropout_tag}.pt"
    )
    if vote_path.exists():
        return torch.load(vote_path, map_location="cpu", weights_only=False)
    enable_mc_dropout(model, args.mcd_dropout)
    image_votes, text_votes = [], []
    for pass_index in tqdm(range(args.mcd_passes), desc="MC Dropout passes"):
        torch.manual_seed(10_000 + pass_index)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(10_000 + pass_index)
        _, image_mu, _ = ab.encode_raw_image_features(
            model, records, preprocess, args.batch_size, args.num_workers, device
        )
        _, text_mu, _ = ab.encode_raw_text_features(
            model, tokenizer, captions, args.text_batch_size or args.batch_size, device
        )
        image_mu_score = image_mu.to(device)
        text_mu_score = text_mu.to(device)
        image_votes.append(cosine_top1_indices(
            image_mu_score, text_mu_score, chunk_size=args.score_chunk_size
        ))
        text_votes.append(cosine_top1_indices(
            text_mu_score, image_mu_score, chunk_size=args.score_chunk_size
        ))
    model.eval()
    result = {
        "i2t": top1_vote_consistency(image_votes),
        "t2i": top1_vote_consistency(text_votes),
    }
    vote_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, vote_path)
    return result


def compute_probvlm_signals(
    adapter_path: str,
    expected_model_path: Path,
    payload: dict[str, torch.Tensor],
    details: dict[str, dict[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    dim = int(payload["image_mu"].shape[1])
    adapter, adapter_metadata = load_probvlm_adapter(adapter_path, dim=dim, device=device)
    trained_model_path = adapter_metadata.get("openclip_model_path")
    if trained_model_path is not None:
        trained_model_path = Path(str(trained_model_path)).resolve()
        if trained_model_path != expected_model_path.resolve():
            raise ValueError(
                f"ProbVLM adapter {adapter_path} was trained for {trained_model_path}, "
                f"not {expected_model_path.resolve()}."
            )

    def tower_uncertainty(tower: Any, values: torch.Tensor) -> dict[str, torch.Tensor]:
        parts: dict[str, list[torch.Tensor]] = {"aleatoric": [], "epistemic": [], "total": []}
        for start in range(0, values.shape[0], args.probvlm_batch_size):
            batch = values[start : start + args.probvlm_batch_size].to(device)
            result = probvlm_uncertainty(
                tower, batch, mc_passes=args.probvlm_mc_passes, dropout=args.probvlm_dropout
            )
            for key in parts:
                parts[key].append(result[key])
        return {key: torch.cat(value) for key, value in parts.items()}

    image_uncertainty = tower_uncertainty(adapter.image, payload["image_mu"])
    text_uncertainty = tower_uncertainty(adapter.text, payload["text_mu"])
    output: dict[str, dict[str, torch.Tensor]] = {}
    for direction, query_uncertainty, candidate_uncertainty in (
        ("i2t", image_uncertainty, text_uncertainty),
        ("t2i", text_uncertainty, image_uncertainty),
    ):
        selected = details[direction]["top1_index"]
        output[direction] = {
            "probvlm_query_total": -query_uncertainty["total"],
            "probvlm_pair_total": -(
                query_uncertainty["total"] + candidate_uncertainty["total"][selected]
            ),
            "probvlm_query_aleatoric": -query_uncertainty["aleatoric"],
            "probvlm_query_epistemic": -query_uncertainty["epistemic"],
        }
    del adapter
    return output


def signal_cost(signal: str, args: argparse.Namespace, ensemble_size: int) -> dict[str, Any]:
    cost = {
        "encoder_forwards": 1,
        "additional_encoder_forwards": 0,
        "adapter_forwards": 0,
        "model_count": 1,
        "requires_training": False,
        "access": "pair-local",
    }
    if signal in {"cosine_margin", "ppk_margin", "negative_softmax_entropy"}:
        cost["access"] = "full-gallery"
    elif signal == "norm_probe_oof":
        cost["requires_training"] = True
        cost["access"] = "pair-local norms"
    elif signal == "mcd_top1_consistency":
        cost["encoder_forwards"] = args.mcd_passes + 1
        cost["additional_encoder_forwards"] = args.mcd_passes
        cost["access"] = "full-gallery per pass"
    elif signal == "ensemble_top1_consistency":
        cost["encoder_forwards"] = ensemble_size
        cost["additional_encoder_forwards"] = ensemble_size - 1
        cost["model_count"] = ensemble_size
        cost["access"] = "full-gallery per model"
    elif signal.startswith("adversarial"):
        cost["access"] = "full-gallery gradients"
        if signal.endswith("pgd"):
            cost["score_gradient_steps"] = args.adversarial_max_iter
    elif signal.startswith("probvlm"):
        cost["adapter_forwards"] = args.probvlm_mc_passes
        cost["requires_training"] = True
        cost["access"] = "query uncertainty" if "query" in signal else "pair uncertainty"
    elif signal in {"query_norm", "candidate_norm", "pair_phi"}:
        cost["access"] = "pair-local norms"
    elif signal in {"pair_eta_approx", "pair_eta_exact"}:
        cost["access"] = "pair-local norms + top1 cosine"
    return cost


def add_confidence_rows(
    rows: list[dict[str, Any]],
    *,
    dataset: str,
    direction: str,
    encoder: str,
    seed: int,
    retriever: str,
    details: dict[str, torch.Tensor],
    signals: dict[str, torch.Tensor],
    args: argparse.Namespace,
    ensemble_size: int,
) -> None:
    labels = details["correct"]
    for signal, confidence in signals.items():
        row = {
            "dataset": dataset,
            "direction": direction,
            "encoder": encoder,
            "seed": seed,
            "retriever": retriever,
            "signal": signal,
            "AUROC": binary_auroc(confidence, labels),
            "queries": int(labels.numel()),
            "correct": int(labels.sum()),
            "top1_accuracy": float(labels.float().mean()),
        }
        row.update(signal_cost(signal, args, ensemble_size))
        rows.append(row)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_confidence(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    keys = ("dataset", "direction", "encoder", "retriever", "signal")
    for row in rows:
        grouped.setdefault(tuple(str(row[key]) for key in keys), []).append(row)
    output = []
    for group_key, group in sorted(grouped.items()):
        values = [float(row["AUROC"]) for row in group]
        item = dict(zip(keys, group_key))
        item.update(
            {
                "AUROC_mean": statistics.fmean(values),
                "AUROC_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "seeds": len(values),
                "encoder_forwards": group[0]["encoder_forwards"],
                "additional_encoder_forwards": group[0]["additional_encoder_forwards"],
                "adapter_forwards": group[0]["adapter_forwards"],
                "model_count": group[0]["model_count"],
                "score_gradient_steps": group[0].get("score_gradient_steps", 0),
                "requires_training": group[0]["requires_training"],
                "access": group[0]["access"],
            }
        )
        output.append(item)
    return output


def aggregate_confidence_across_datasets(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Macro-average datasets within each seed, then summarize over seeds."""
    per_seed_keys = ("direction", "encoder", "retriever", "signal", "seed")
    per_seed: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        per_seed.setdefault(tuple(str(row[key]) for key in per_seed_keys), []).append(row)

    summary_keys = ("direction", "encoder", "retriever", "signal")
    grouped: dict[tuple[str, ...], list[tuple[float, int, dict[str, Any]]]] = {}
    for key, group in per_seed.items():
        dataset_count = len({str(row["dataset"]) for row in group})
        macro_auroc = statistics.fmean(float(row["AUROC"]) for row in group)
        grouped.setdefault(key[:-1], []).append((macro_auroc, dataset_count, group[0]))

    output = []
    for group_key, seed_values in sorted(grouped.items()):
        values = [value for value, _, _ in seed_values]
        dataset_counts = {count for _, count, _ in seed_values}
        if len(dataset_counts) != 1:
            raise ValueError(
                f"Inconsistent dataset counts across seeds for {group_key}: {dataset_counts}"
            )
        first = seed_values[0][2]
        item = dict(zip(summary_keys, group_key))
        item.update(
            {
                "AUROC_mean": statistics.fmean(values),
                "AUROC_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "seeds": len(values),
                "datasets": dataset_counts.pop(),
                "encoder_forwards": first["encoder_forwards"],
                "additional_encoder_forwards": first["additional_encoder_forwards"],
                "adapter_forwards": first["adapter_forwards"],
                "model_count": first["model_count"],
                "score_gradient_steps": first.get("score_gradient_steps", 0),
                "requires_training": first["requires_training"],
                "access": first["access"],
            }
        )
        output.append(item)
    return output


def aggregate_retrieval(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("dataset", "direction", "encoder", "retriever")
    metrics = ("R@1", "R@5", "R@10", "MRR", "MedianRank")
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(str(row[key]) for key in keys), []).append(row)
    output = []
    for group_key, group in sorted(grouped.items()):
        item = dict(zip(keys, group_key))
        item["seeds"] = len(group)
        for metric in metrics:
            values = [float(row[metric]) for row in group]
            item[f"{metric}_mean"] = statistics.fmean(values)
            item[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        output.append(item)
    return output


def main() -> None:
    args = parse_args()
    if len(args.openclip_model_path) != len(args.vmf_model_path):
        raise ValueError("Provide the same number of OpenCLIP and vMF checkpoints.")
    if args.probvlm_adapter_path and len(args.probvlm_adapter_path) != len(args.openclip_model_path):
        raise ValueError("Provide either zero ProbVLM adapters or one per OpenCLIP checkpoint.")
    if not args.skip_ensemble and len(args.openclip_model_path) != 3:
        raise ValueError("Deep Ensemble consistency requires exactly three OpenCLIP checkpoints.")

    os.environ["VMF_CLIP_DATA_ROOT"] = str(Path(args.data_root).resolve())
    output_dir = Path(args.output_dir)
    args.cache_dir = args.cache_dir or str(output_dir / "embedding_cache")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    openclip_paths = [ab.resolve_checkpoint_path(path) for path in args.openclip_model_path]
    vmf_paths = [ab.resolve_checkpoint_path(path) for path in args.vmf_model_path]

    confidence_rows: list[dict[str, Any]] = []
    retrieval_rows: list[dict[str, Any]] = []
    run_metadata: dict[str, Any] = {"args": vars(args), "datasets": {}}

    for data_arg, dataset_label in base.resolve_dataset_jobs(args.data):
        split = args.split or default_split_for_data(data_arg)
        records = base.load_records(data_arg, split)
        if args.max_samples is not None:
            records = records[: args.max_samples]
        captions, image_to_text, text_to_image = base.build_ground_truth(records)
        positives = {
            "i2t": normalize_positives(image_to_text),
            "t2i": normalize_positives(text_to_image),
        }
        run_metadata["datasets"][dataset_label] = {
            "split": split, "images": len(records), "texts": len(captions)
        }

        encoded: dict[str, list[dict[str, Any]]] = {"openclip": [], "vmf_clip": []}
        mcd_by_seed: list[dict[str, torch.Tensor] | None] = []

        for encoder, paths, source, model_name in (
            ("openclip", openclip_paths, Path(args.openclip_source_path), args.openclip_model_name),
            ("vmf_clip", vmf_paths, Path(args.vmf_source_path), args.vmf_model_name),
        ):
            for seed, model_path in enumerate(paths):
                print(f"[{dataset_label}] loading {encoder} seed {seed}: {model_path}")
                model, tokenizer, preprocess, vmf_ppk_logits, metadata, resolved_name = ab.load_model(
                    source_path=source,
                    model_path=model_path,
                    model_name_cli=model_name,
                    device=device,
                )
                payload = load_or_encode(
                    model, tokenizer, preprocess, records, captions, model_path,
                    dataset_label, args, device,
                )
                payload["metadata"] = metadata
                payload["model_name"] = resolved_name
                payload["logit_scale"] = model_logit_scale(model)
                payload["vmf_ppk_logits"] = vmf_ppk_logits
                encoded[encoder].append(payload)

                if encoder == "openclip":
                    mcd = None
                    if not args.skip_mcd:
                        mcd = stochastic_top1_votes(
                            model, tokenizer, preprocess, records, captions,
                            model_path, dataset_label, args, device,
                        )
                    mcd_by_seed.append(mcd)
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        ensemble_signals: dict[str, torch.Tensor] = {}
        if not args.skip_ensemble:
            i2t_votes, t2i_votes = [], []
            for payload in encoded["openclip"]:
                image_mu_score = payload["image_mu"].to(device)
                text_mu_score = payload["text_mu"].to(device)
                i2t_votes.append(cosine_top1_indices(
                    image_mu_score, text_mu_score, chunk_size=args.score_chunk_size
                ))
                t2i_votes.append(cosine_top1_indices(
                    text_mu_score, image_mu_score, chunk_size=args.score_chunk_size
                ))
            ensemble_signals = {
                "i2t": top1_vote_consistency(i2t_votes),
                "t2i": top1_vote_consistency(t2i_votes),
            }

        all_details: dict[str, list[dict[str, dict[str, torch.Tensor]]]] = {
            "openclip": [], "vmf_clip": []
        }
        for encoder, payloads in encoded.items():
            for seed, payload in enumerate(payloads):
                image_mu_score = payload["image_mu"].to(device)
                text_mu_score = payload["text_mu"].to(device)
                details = {
                    "i2t": cosine_top1_details(
                        image_mu_score, text_mu_score, positives["i2t"],
                        payload["image_norm"], payload["text_norm"],
                        logit_scale=payload["logit_scale"], chunk_size=args.score_chunk_size,
                    ),
                    "t2i": cosine_top1_details(
                        text_mu_score, image_mu_score, positives["t2i"],
                        payload["text_norm"], payload["image_norm"],
                        logit_scale=payload["logit_scale"], chunk_size=args.score_chunk_size,
                    ),
                }
                all_details[encoder].append(details)

                image_reference, image_reference_source = ab.resolve_reference_norm(
                    payload["metadata"], "image", payload["image_norm"]
                )
                text_reference, text_reference_source = ab.resolve_reference_norm(
                    payload["metadata"], "text", payload["text_norm"]
                )
                dim = int(payload["image_mu"].shape[1])
                image_kappa = ab.norm_to_kappa(
                    payload["image_norm"], image_reference,
                    c0=args.target_confidence, d=dim,
                )
                text_kappa = ab.norm_to_kappa(
                    payload["text_norm"], text_reference,
                    c0=args.target_confidence, d=dim,
                )
                kappas = {"image": image_kappa, "text": text_kappa}

                for direction, query_tower, candidate_tower in (
                    ("i2t", "image", "text"), ("t2i", "text", "image")
                ):
                    detail = details[direction]
                    retrieval_row = {
                        "dataset": dataset_label,
                        "direction": direction,
                        "encoder": encoder,
                        "seed": seed,
                        "retriever": "cosine",
                    }
                    retrieval_row.update(retrieval_metrics(detail["rank"]))
                    retrieval_rows.append(retrieval_row)

                    query_kappa = kappas[query_tower]
                    candidate_kappa = kappas[candidate_tower][detail["top1_index"]]
                    signals = {
                        "top1_cosine": detail["top1_cosine"],
                        "cosine_margin": detail["cosine_margin"],
                        "negative_softmax_entropy": detail["negative_softmax_entropy"],
                        "query_norm": detail["query_norm"],
                        "candidate_norm": detail["candidate_norm"],
                        "pair_phi": pair_phi(query_kappa, candidate_kappa, rfunc.R),
                        "pair_eta_approx": pair_eta_approx(
                            query_kappa, candidate_kappa, detail["top1_cosine"], dim
                        ),
                        "pair_eta_exact": pair_eta_exact(
                            query_kappa, candidate_kappa, detail["top1_cosine"], rfunc.R
                        ),
                        "shuf_both_pair_eta_approx": shuf_both_pair_eta_approx(
                            query_kappa, candidate_kappa, detail["top1_cosine"], dim,
                        ),
                        "norm_probe_oof": norm_probe_oof(
                            detail["query_norm"], detail["candidate_norm"], detail["correct"],
                            folds=args.probe_folds, seed=args.probe_seed,
                        ),
                    }
                    if encoder == "openclip":
                        if mcd_by_seed[seed] is not None:
                            signals["mcd_top1_consistency"] = mcd_by_seed[seed][direction]
                        if ensemble_signals:
                            signals["ensemble_top1_consistency"] = ensemble_signals[direction]
                        query_mu = image_mu_score if direction == "i2t" else text_mu_score
                        candidate_mu = text_mu_score if direction == "i2t" else image_mu_score
                        if args.adversarial in {"linear", "both"}:
                            signals["adversarial_linear"] = adversarial_linear_confidence(
                                query_mu, candidate_mu, chunk_size=args.score_chunk_size
                            )
                        if args.adversarial in {"pgd", "both"}:
                            signals["adversarial_pgd"] = adversarial_pgd_confidence(
                                query_mu, candidate_mu,
                                step_size=args.adversarial_step_size,
                                max_iter=args.adversarial_max_iter,
                            )
                    add_confidence_rows(
                        confidence_rows,
                        dataset=dataset_label,
                        direction=direction,
                        encoder=encoder,
                        seed=seed,
                        retriever="cosine",
                        details=detail,
                        signals=signals,
                        args=args,
                        ensemble_size=len(openclip_paths),
                    )

                if encoder == "vmf_clip" and not args.skip_ppk:
                    ppk_details = {
                        direction: ppk_top1_details(
                            payload["vmf_ppk_logits"],
                            image_mu_score,
                            text_mu_score,
                            image_kappa,
                            text_kappa,
                            positives[direction],
                            payload["image_norm"],
                            payload["text_norm"],
                            direction=direction,
                            chunk_size=args.score_chunk_size,
                        )
                        for direction in ("i2t", "t2i")
                    }
                    for direction, query_tower, candidate_tower in (
                        ("i2t", "image", "text"), ("t2i", "text", "image")
                    ):
                        detail = ppk_details[direction]
                        retrieval_row = {
                            "dataset": dataset_label,
                            "direction": direction,
                            "encoder": encoder,
                            "seed": seed,
                            "retriever": "ppk",
                        }
                        retrieval_row.update(retrieval_metrics(detail["rank"]))
                        retrieval_rows.append(retrieval_row)

                        query_kappa = kappas[query_tower]
                        candidate_kappa = kappas[candidate_tower][detail["top1_index"]]
                        query_mu_dir = image_mu_score if direction == "i2t" else text_mu_score
                        cand_mu_dir = text_mu_score if direction == "i2t" else image_mu_score
                        selected_cos = (
                            query_mu_dir.float().cpu()
                            * cand_mu_dir.float().cpu()[detail["top1_index"]]
                        ).sum(dim=1)
                        ppk_signals = {
                            "ppk_margin": detail["score_margin"],
                            "negative_softmax_entropy": detail["negative_softmax_entropy"],
                            "query_norm": detail["query_norm"],
                            "candidate_norm": detail["candidate_norm"],
                            "pair_phi": pair_phi(query_kappa, candidate_kappa, rfunc.R),
                            "pair_eta_approx": pair_eta_approx(
                                query_kappa, candidate_kappa, selected_cos, dim
                            ),
                            "pair_eta_exact": pair_eta_exact(
                                query_kappa, candidate_kappa, selected_cos, rfunc.R
                            ),
                            "shuf_both_pair_eta_approx": shuf_both_pair_eta_approx(
                                query_kappa, candidate_kappa, selected_cos, dim,
                            ),
                        }
                        add_confidence_rows(
                            confidence_rows,
                            dataset=dataset_label,
                            direction=direction,
                            encoder=encoder,
                            seed=seed,
                            retriever="ppk",
                            details=detail,
                            signals=ppk_signals,
                            args=args,
                            ensemble_size=len(openclip_paths),
                        )

                run_metadata.setdefault("reference_norms", []).append(
                    {
                        "dataset": dataset_label, "encoder": encoder, "seed": seed,
                        "image": image_reference, "image_source": image_reference_source,
                        "text": text_reference, "text_source": text_reference_source,
                    }
                )

        if args.probvlm_adapter_path:
            for seed, adapter_path in enumerate(args.probvlm_adapter_path):
                payload = encoded["openclip"][seed]
                details = all_details["openclip"][seed]
                probvlm = compute_probvlm_signals(
                    adapter_path, openclip_paths[seed], payload, details, args, device
                )
                for direction in ("i2t", "t2i"):
                    add_confidence_rows(
                        confidence_rows,
                        dataset=dataset_label,
                        direction=direction,
                        encoder="openclip",
                        seed=seed,
                        retriever="cosine",
                        details=details[direction],
                        signals=probvlm[direction],
                        args=args,
                        ensemble_size=len(openclip_paths),
                    )

    aggregate_rows = aggregate_confidence(confidence_rows)
    dataset_average_rows = aggregate_confidence_across_datasets(confidence_rows)
    retrieval_aggregate_rows = aggregate_retrieval(retrieval_rows)
    write_csv(output_dir / "retrieval_per_seed.csv", retrieval_rows)
    write_csv(output_dir / "retrieval_mean_std.csv", retrieval_aggregate_rows)
    write_csv(output_dir / "confidence_per_seed.csv", confidence_rows)
    write_csv(output_dir / "confidence_mean_std.csv", aggregate_rows)
    write_csv(output_dir / "confidence_dataset_average.csv", dataset_average_rows)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Saved retrieval metrics to {output_dir / 'retrieval_mean_std.csv'}")
    print(f"Saved confidence AUROC to {output_dir / 'confidence_mean_std.csv'}")
    print(f"Saved table-ready averages to {output_dir / 'confidence_dataset_average.csv'}")


if __name__ == "__main__":
    main()


"""
# Run from the repository root:

CUDA_VISIBLE_DEVICES=0 python \
  lib/table2_confidence_benchmark_angle.py \
  --openclip-model-path \
    logs/openclip_vit_b32_cc3m_baseline_seed0/checkpoints/epoch_30.pt \
  --openclip-model-path \
    logs/openclip_vit_b32_cc3m_baseline_seed1/checkpoints/epoch_30.pt \
  --openclip-model-path \
    logs/openclip_vit_b32_cc3m_baseline_seed2/checkpoints/epoch_30.pt \
  --vmf-model-path \
    logs/vmf_clip_vit_b32_cc3m_c03_seed0/checkpoints/epoch_30.pt \
  --vmf-model-path \
    logs/vmf_clip_vit_b32_cc3m_c03_seed1/checkpoints/epoch_30.pt \
  --vmf-model-path \
    logs/vmf_clip_vit_b32_cc3m_c03_seed2/checkpoints/epoch_30.pt \
  --data coco,flickr,wit \
  --data-root data \
  --mcd-passes 50 \
  --adversarial linear \
  --batch-size 64 \
  --score-chunk-size 512 \
  --cache-dir outputs/table2_confidence/embedding_cache \
  --output-dir outputs/table2_confidence_angle
"""
