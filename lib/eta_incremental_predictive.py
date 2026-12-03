#!/usr/bin/env python3
"""Measure the incremental predictive value of pair eta for top-1 correctness.

For each dataset, direction, seed, encoder, and retriever, compare an
out-of-fold logistic probe using a gallery-derived baseline confidence signal
with the same probe augmented by the implementation-consistent approximate
pair eta.  The evaluated baselines are native top-1 score, score margin, and
negative predictive entropy (larger values always mean more confidence).

This script intentionally consumes the embedding cache produced by
``table2_confidence_benchmark_angle.py``.  It never re-encodes the data, but it
does recompute retrieval, entropy, the selected candidate, and eta using the
current definitions in the source tree.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import retrieval_base as base
import table1_ablation as ab
import table2_confidence_benchmark_angle as bench
from norm_analysis import VMF_CLIP_SRC, default_split_for_data, import_open_clip_from_source
from table2_confidence_core import EPS, binary_auroc, cosine_top1_details


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "eta_incremental_predictive"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openclip-model-path", action="append", required=True)
    parser.add_argument("--vmf-model-path", action="append", required=True)
    parser.add_argument("--vmf-source-path", default=str(VMF_CLIP_SRC))
    parser.add_argument("--data", default=None, help="coco,flickr,wit; default runs all three")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--cache-dir",
        default=str(PROJECT_ROOT / "outputs" / "table2_confidence" / "embedding_cache"),
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--target-confidence", type=float, default=0.3)
    parser.add_argument("--score-chunk-size", type=int, default=1024)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold-seed", type=int, default=12345)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--threads", type=int, default=0)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_metadata_and_scale(path: Path) -> tuple[dict[str, Any], float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    metadata = checkpoint if isinstance(checkpoint, dict) else {}
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    scale_value = None
    if isinstance(state, dict):
        for key in ("logit_scale", "module.logit_scale", "model.logit_scale"):
            if key in state:
                scale_value = state[key]
                break
    scale = 1.0 if scale_value is None else float(scale_value.detach().float().exp().clamp(max=100.0))
    return metadata, scale


def fit_logistic_newton(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    weight_decay: float,
    max_iter: int,
) -> torch.Tensor:
    """Small ridge-logistic fit using Newton/IRLS (features exclude intercept)."""
    x = features.detach().double().cpu()
    y = labels.detach().double().cpu()
    design = torch.cat((x, torch.ones(x.shape[0], 1, dtype=torch.float64)), dim=1)
    weights = torch.zeros(design.shape[1], dtype=torch.float64)
    ridge = torch.eye(design.shape[1], dtype=torch.float64) * float(weight_decay)
    ridge[-1, -1] = 0.0
    for _ in range(max_iter):
        logits = design @ weights
        probabilities = torch.sigmoid(logits)
        gradient = design.T @ (probabilities - y) / y.numel() + ridge @ weights
        variance = (probabilities * (1.0 - probabilities)).clamp_min(1e-8)
        hessian = (design.T * variance) @ design / y.numel() + ridge
        step = torch.linalg.solve(hessian, gradient)
        weights = weights - step
        if float(step.abs().max()) < 1e-8:
            break
    return weights


def stratified_folds(labels: torch.Tensor, folds: int, seed: int) -> torch.Tensor:
    labels = labels.detach().bool().cpu()
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    folds = min(int(folds), n_pos, n_neg)
    if folds < 2:
        raise ValueError("Incremental probe requires at least two positive and negative examples")
    assignment = torch.empty(labels.numel(), dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    for value in (False, True):
        indices = torch.where(labels == value)[0]
        indices = indices[torch.randperm(indices.numel(), generator=generator)]
        assignment[indices] = torch.arange(indices.numel()) % folds
    return assignment


def logistic_oof(
    features: torch.Tensor,
    labels: torch.Tensor,
    fold_ids: torch.Tensor,
    *,
    weight_decay: float,
    max_iter: int,
) -> torch.Tensor:
    features = torch.as_tensor(features, dtype=torch.float64).detach().cpu()
    if features.ndim == 1:
        features = features[:, None]
    labels = labels.detach().bool().cpu()
    predictions = torch.empty(labels.numel(), dtype=torch.float64)
    for fold in range(int(fold_ids.max()) + 1):
        train = fold_ids != fold
        test = ~train
        mean = features[train].mean(dim=0)
        std = features[train].std(dim=0, unbiased=False).clamp_min(EPS)
        train_x = (features[train] - mean) / std
        test_x = (features[test] - mean) / std
        weights = fit_logistic_newton(
            train_x, labels[train], weight_decay=weight_decay, max_iter=max_iter
        )
        design = torch.cat(
            (test_x, torch.ones(test_x.shape[0], 1, dtype=torch.float64)), dim=1
        )
        predictions[test] = torch.sigmoid(design @ weights)
    return predictions


def binary_log_loss(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    predictions = predictions.detach().double().cpu().clamp(1e-12, 1.0 - 1e-12)
    labels = labels.detach().double().cpu()
    return float(F.binary_cross_entropy(predictions, labels))


def incremental_rows(
    *,
    dataset: str,
    direction: str,
    encoder: str,
    seed: int,
    retriever: str,
    details: dict[str, torch.Tensor],
    pair_eta: torch.Tensor,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    labels = details["correct"].detach().bool().cpu()
    eta = pair_eta.detach().double().cpu()
    baselines = {
        "top1_score": details["top1_score"],
        "score_margin": details["score_margin"],
        "negative_softmax_entropy": details["negative_softmax_entropy"],
    }
    fold_ids = stratified_folds(labels, args.folds, args.fold_seed + seed)
    eta_predictions = logistic_oof(
        eta, labels, fold_ids,
        weight_decay=args.weight_decay, max_iter=args.max_iter,
    )
    eta_auroc = binary_auroc(eta_predictions, labels)
    eta_log_loss = binary_log_loss(eta_predictions, labels)
    rows = []
    for baseline_name, baseline_value in baselines.items():
        baseline = torch.as_tensor(baseline_value, dtype=torch.float64).detach().cpu()
        baseline_predictions = logistic_oof(
            baseline, labels, fold_ids,
            weight_decay=args.weight_decay, max_iter=args.max_iter,
        )
        augmented_predictions = logistic_oof(
            torch.stack((baseline, eta), dim=1), labels, fold_ids,
            weight_decay=args.weight_decay, max_iter=args.max_iter,
        )
        baseline_auroc = binary_auroc(baseline_predictions, labels)
        augmented_auroc = binary_auroc(augmented_predictions, labels)
        baseline_log_loss = binary_log_loss(baseline_predictions, labels)
        augmented_log_loss = binary_log_loss(augmented_predictions, labels)
        rows.append(
            {
                "dataset": dataset,
                "direction": direction,
                "encoder": encoder,
                "seed": seed,
                "retriever": retriever,
                "baseline": baseline_name,
                "queries": int(labels.numel()),
                "correct": int(labels.sum()),
                "top1_accuracy": float(labels.double().mean()),
                "eta_oof_AUROC": eta_auroc,
                "eta_oof_log_loss": eta_log_loss,
                "baseline_oof_AUROC": baseline_auroc,
                "baseline_plus_eta_oof_AUROC": augmented_auroc,
                "delta_AUROC": augmented_auroc - baseline_auroc,
                "baseline_oof_log_loss": baseline_log_loss,
                "baseline_plus_eta_oof_log_loss": augmented_log_loss,
                "delta_log_loss": augmented_log_loss - baseline_log_loss,
            }
        )
    return rows


def aggregate_dataset_average(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Macro-average datasets in each seed, then report mean/sample SD over seeds."""
    metrics = (
        "eta_oof_AUROC",
        "eta_oof_log_loss",
        "baseline_oof_AUROC",
        "baseline_plus_eta_oof_AUROC",
        "delta_AUROC",
        "baseline_oof_log_loss",
        "baseline_plus_eta_oof_log_loss",
        "delta_log_loss",
    )
    seed_keys = ("direction", "encoder", "retriever", "baseline", "seed")
    per_seed: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        per_seed.setdefault(tuple(str(row[key]) for key in seed_keys), []).append(row)

    summary_keys = seed_keys[:-1]
    grouped: dict[tuple[str, ...], list[dict[str, float]]] = {}
    dataset_counts: dict[tuple[str, ...], set[int]] = {}
    for key, group in per_seed.items():
        macro = {metric: statistics.fmean(float(row[metric]) for row in group) for metric in metrics}
        grouped.setdefault(key[:-1], []).append(macro)
        dataset_counts.setdefault(key[:-1], set()).add(len({row["dataset"] for row in group}))

    output = []
    for key, seed_values in sorted(grouped.items()):
        if len(dataset_counts[key]) != 1:
            raise ValueError(f"Inconsistent dataset counts for {key}: {dataset_counts[key]}")
        item: dict[str, Any] = dict(zip(summary_keys, key))
        item["seeds"] = len(seed_values)
        item["datasets"] = dataset_counts[key].pop()
        for metric in metrics:
            values = [row[metric] for row in seed_values]
            item[f"{metric}_mean"] = statistics.fmean(values)
            item[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        output.append(item)
    return output


def main() -> None:
    args = parse_args()
    if len(args.openclip_model_path) != len(args.vmf_model_path):
        raise ValueError("Provide the same number of OpenCLIP and vMF checkpoints")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    os.environ["VMF_CLIP_DATA_ROOT"] = str(Path(args.data_root).resolve())
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    openclip_paths = [ab.resolve_checkpoint_path(path) for path in args.openclip_model_path]
    vmf_paths = [ab.resolve_checkpoint_path(path) for path in args.vmf_model_path]
    _, vmf_ppk_logits = import_open_clip_from_source(Path(args.vmf_source_path))
    all_rows: list[dict[str, Any]] = []
    run_metadata: dict[str, Any] = {"args": vars(args), "datasets": {}, "definitions": {}}
    run_metadata["definitions"] = {
        "target": "retriever-specific top-1 correctness",
        "eta": "implementation-consistent approximate pair eta at selected top-1 cosine",
        "kappa": "Banerjee MLE approximation from norm with eval-mean reference and c0",
        "incremental_model": "5-fold stratified OOF ridge logistic regression",
        "score": "native retriever top-1 score",
        "entropy": "negative softmax entropy of native retrieval logits",
    }

    for data_arg, dataset_label in base.resolve_dataset_jobs(args.data):
        split = args.split or default_split_for_data(data_arg)
        records = base.load_records(data_arg, split)
        captions, image_to_text, text_to_image = base.build_ground_truth(records)
        positives = {
            "i2t": bench.normalize_positives(image_to_text),
            "t2i": bench.normalize_positives(text_to_image),
        }
        run_metadata["datasets"][dataset_label] = {
            "split": split, "images": len(records), "texts": len(captions)
        }

        for encoder, paths in (("openclip", openclip_paths), ("vmf_clip", vmf_paths)):
            for seed, model_path in enumerate(paths):
                path = bench.cache_path(cache_dir, model_path, dataset_label, None)
                if not path.exists():
                    raise FileNotFoundError(f"Required embedding cache does not exist: {path}")
                print(f"[{dataset_label}] {encoder} seed {seed}: loading {path.name}", flush=True)
                payload = torch.load(path, map_location="cpu", weights_only=False)
                metadata, logit_scale = checkpoint_metadata_and_scale(model_path)
                image_mu = payload["image_mu"].float()
                text_mu = payload["text_mu"].float()
                image_norm = payload["image_norm"].float()
                text_norm = payload["text_norm"].float()
                dim = int(image_mu.shape[1])
                image_reference, image_source = ab.resolve_reference_norm(metadata, "image", image_norm)
                text_reference, text_source = ab.resolve_reference_norm(metadata, "text", text_norm)
                image_kappa = ab.norm_to_kappa(
                    image_norm, image_reference, c0=args.target_confidence, d=dim
                )
                text_kappa = ab.norm_to_kappa(
                    text_norm, text_reference, c0=args.target_confidence, d=dim
                )
                run_metadata.setdefault("models", []).append(
                    {
                        "dataset": dataset_label, "encoder": encoder, "seed": seed,
                        "checkpoint": str(model_path), "logit_scale": logit_scale,
                        "image_reference_norm": image_reference, "image_reference_source": image_source,
                        "text_reference_norm": text_reference, "text_reference_source": text_source,
                    }
                )

                cosine_details = {
                    "i2t": cosine_top1_details(
                        image_mu, text_mu, positives["i2t"], image_norm, text_norm,
                        logit_scale=logit_scale, chunk_size=args.score_chunk_size,
                    ),
                    "t2i": cosine_top1_details(
                        text_mu, image_mu, positives["t2i"], text_norm, image_norm,
                        logit_scale=logit_scale, chunk_size=args.score_chunk_size,
                    ),
                }
                for direction, query_kappa, candidate_kappa, query_mu, candidate_mu in (
                    ("i2t", image_kappa, text_kappa, image_mu, text_mu),
                    ("t2i", text_kappa, image_kappa, text_mu, image_mu),
                ):
                    details = cosine_details[direction]
                    selected = details["top1_index"]
                    eta = bench.pair_eta_approx(
                        query_kappa, candidate_kappa[selected], details["top1_score"], dim
                    )
                    all_rows.extend(
                        incremental_rows(
                            dataset=dataset_label, direction=direction, encoder=encoder,
                            seed=seed, retriever="cosine", details=details, pair_eta=eta, args=args,
                        )
                    )

                if encoder == "vmf_clip":
                    ppk_details = {
                        direction: bench.ppk_top1_details(
                            vmf_ppk_logits, image_mu, text_mu, image_kappa, text_kappa,
                            positives[direction], image_norm, text_norm,
                            direction=direction, chunk_size=args.score_chunk_size,
                        )
                        for direction in ("i2t", "t2i")
                    }
                    for direction, query_kappa, candidate_kappa, query_mu, candidate_mu in (
                        ("i2t", image_kappa, text_kappa, image_mu, text_mu),
                        ("t2i", text_kappa, image_kappa, text_mu, image_mu),
                    ):
                        details = ppk_details[direction]
                        selected = details["top1_index"]
                        selected_cosine = (query_mu * candidate_mu[selected]).sum(dim=1)
                        eta = bench.pair_eta_approx(
                            query_kappa, candidate_kappa[selected], selected_cosine, dim
                        )
                        all_rows.extend(
                            incremental_rows(
                                dataset=dataset_label, direction=direction, encoder=encoder,
                                seed=seed, retriever="ppk", details=details, pair_eta=eta, args=args,
                            )
                        )

                write_csv(output_dir / "incremental_per_condition.partial.csv", all_rows)
                del payload, image_mu, text_mu, image_norm, text_norm

    summary_rows = aggregate_dataset_average(all_rows)
    write_csv(output_dir / "incremental_per_condition.csv", all_rows)
    write_csv(output_dir / "incremental_dataset_average.csv", summary_rows)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(all_rows)} condition rows to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
