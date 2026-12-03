#!/usr/bin/env python3
"""Selective retrieval and norm/PPK ablations for OpenCLIP vs vMF-CLIP."""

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
import selective_retrieval as old
from grid_utils import (
    DEFAULT_EMBED_CACHE_DIR,
    OPENCLIP_SRC,
    VMF_CLIP_SRC,
    compute_embed_cache_key,
    load_or_encode_images,
    load_or_encode_texts,
    find_model_run_name,
    infer_vmf_clip_target_confidences,
    load_model,
    resolve_checkpoint_path,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COVERAGES = old.DEFAULT_COVERAGES
SUMMARY_COVERAGES = old.SUMMARY_COVERAGES
EPS = old.EPS

MODEL_DISPLAY = {"openclip": "OpenCLIP", "vmf_clip": "vMF-CLIP"}
SIGNAL_DISPLAY = dict(old.SIGNAL_DISPLAY)
PLOT_SIGNAL_ORDER = old.PLOT_SIGNAL_ORDER
PLOT_COLOR_MAP = old.PLOT_COLOR_MAP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate selective retrieval, random/shuffled controls, and norm-aware ablations."
    )
    parser.add_argument("--openclip-model-path", required=True)
    parser.add_argument("--vmf-clip-model-path", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--text-batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--score-chunk-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--openclip-model-name", default=None)
    parser.add_argument("--vmf-clip-model-name", default=None)
    parser.add_argument("--vmf-clip-image-reference-norm", type=float, default=None,
                        help="Reference image norm for kappa reconstruction (e.g. held-out CC3M mean); "
                             "defaults to the per-evaluation-set mean when unset.")
    parser.add_argument("--vmf-clip-text-reference-norm", type=float, default=None,
                        help="Reference text norm for kappa reconstruction; see above.")
    parser.add_argument("--vmf-clip-target-confidence", type=float, default=None)
    parser.add_argument("--vmf-clip-image-target-confidence", type=float, default=None)
    parser.add_argument("--vmf-clip-text-target-confidence", type=float, default=None)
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
    parser.add_argument("--output-json", default="results_selective_and_ablation_vmf_clip.json")
    parser.add_argument("--query-jsonl", default="results_query_details_vmf_clip.jsonl")
    parser.add_argument("--selective-summary-csv", default="results_selective_summary_vmf_clip.csv")
    parser.add_argument("--retrieval-summary-csv", default="results_retrieval_score_ablation_vmf_clip.csv")
    parser.add_argument("--plot-dir", default="plots_selective_retrieval_vmf_clip")
    parser.add_argument("--embedding-cache-dir", default=str(DEFAULT_EMBED_CACHE_DIR))
    parser.add_argument(
        "--output-dir-label",
        default=None,
        help="Canonical config label (e.g. ci03_ct05). When set, results go to "
             "outputs/retrieval_selective_Open_CLIP_vs_vmf_clip_<label>/ regardless of the "
             "checkpoint's run name; aggregate_table1_grid.py and the heatmap scripts "
             "expect this naming.",
    )
    return parser.parse_args()


parse_float_list = old.parse_float_list
parse_coverage_values = old.parse_coverage_values
alpha_tag = old.alpha_tag
normalize_positive_mapping = old.normalize_positive_mapping
zscore = old.zscore
log_norm_zscore = old.log_norm_zscore
rank_metrics_from_ranks = old.rank_metrics_from_ranks
make_score_configs = old.make_score_configs
make_shuffled = old.make_shuffled
maybe_prepare_kappa = old.maybe_prepare_kappa
compute_score_chunk_extended = old.compute_score_chunk_extended
compute_query_details = old.compute_query_details
build_confidence_signals = old.build_confidence_signals
stable_int_seed = old.stable_int_seed
coverage_result_from_order = old.coverage_result_from_order
coverage_result_from_ranks = old.coverage_result_from_ranks
random_coverage_results = old.random_coverage_results
shuffled_coverage_results = old.shuffled_coverage_results
compute_selective_auc = old.compute_selective_auc
maybe_float = old.maybe_float
build_query_rows = old.build_query_rows
write_query_jsonl = old.write_query_jsonl
write_csv = old.write_csv
select_coverage_value = old.select_coverage_value
build_selective_summary_rows = old.build_selective_summary_rows
build_retrieval_summary_rows = old.build_retrieval_summary_rows


def make_output_base_dir(openclip_model_path: Path, vmf_clip_model_path: Path) -> Path:
    return REPO_ROOT / "outputs" / (
        f"retrieval_selective_{find_model_run_name(openclip_model_path)}"
        f"_vs_{find_model_run_name(vmf_clip_model_path)}"
    )


resolve_output_path = old.resolve_output_path


def plot_selective_curves(plot_dir: Path, results: list[dict[str, Any]]) -> list[str]:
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


def evaluate_model_on_dataset(
    *,
    model_kind: str,
    source_path: Path,
    model_path: Path,
    model_name_cli: str | None,
    args: argparse.Namespace,
    image_target_confidence: float | None,
    text_target_confidence: float | None,
    score_configs: list[dict[str, Any]],
    embedding_cache_dir: Path | None,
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
        effective_split = args.split or old.default_split_for_data(data_arg)
        records = base.load_records(data_arg, effective_split)
        if args.max_samples is not None:
            records = records[: args.max_samples]
        captions, image_to_text, text_to_image = base.build_ground_truth(records)

        cache_key = compute_embed_cache_key(model_path, data_arg, effective_split, need_kappa, args.max_samples)
        image_mu, image_kappa, image_norm = load_or_encode_images(
            embedding_cache_dir, cache_key,
            model, records, preprocess, args.batch_size, args.num_workers, device, need_kappa
        )
        text_batch_size = args.text_batch_size or args.batch_size
        text_mu, text_kappa, text_norm = load_or_encode_texts(
            embedding_cache_dir, cache_key,
            model, tokenizer, captions, text_batch_size, device, need_kappa
        )

        if need_kappa:
            dim = image_mu.shape[-1]
            # Banerjee kappa (Table1/training-aligned); was base.reconstruct_norm_derived_kappa
            # (simplified pyc formula). Beta unchanged (eval-set mean norm * (1-c0)/c0), per modality
            # using the separate image/text target confidences (ci/ct).
            if image_kappa is None and image_target_confidence is not None:
                image_kappa = old.reconstruct_norm_derived_kappa_banerjee(
                    image_norm, dim, image_target_confidence,
                    reference_norm=args.vmf_clip_image_reference_norm)
            if text_kappa is None and text_target_confidence is not None:
                text_kappa = old.reconstruct_norm_derived_kappa_banerjee(
                    text_norm, dim, text_target_confidence,
                    reference_norm=args.vmf_clip_text_reference_norm)
        if need_kappa and (image_kappa is None or text_kappa is None):
            raise ValueError("PPK retrieval requires kappas or modality-specific target-confidence reconstruction.")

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

        datasets[dataset_label] = {
            "dataset": dataset_label,
            "source": data_arg,
            "split": effective_split,
            "model_name": model_name,
            "checkpoint_metadata_keys": sorted(metadata.keys())[:32],
            "score_variants": score_variants,
        }
    return datasets


def main() -> None:
    args = parse_args()
    coverage_values = parse_coverage_values(args.coverage_values)
    norm_alphas = parse_float_list(args.norm_alpha_values)

    openclip_model_path = resolve_checkpoint_path(args.openclip_model_path)
    vmf_clip_model_path = resolve_checkpoint_path(args.vmf_clip_model_path)
    if args.output_dir_label:
        output_base_dir = REPO_ROOT / "outputs" / f"retrieval_selective_Open_CLIP_vs_vmf_clip_{args.output_dir_label}"
    else:
        output_base_dir = make_output_base_dir(openclip_model_path, vmf_clip_model_path)
    output_json_path = resolve_output_path(args.output_json, output_base_dir)
    query_jsonl_path = resolve_output_path(args.query_jsonl, output_base_dir)
    selective_summary_csv_path = resolve_output_path(args.selective_summary_csv, output_base_dir)
    retrieval_summary_csv_path = resolve_output_path(args.retrieval_summary_csv, output_base_dir)
    plot_dir = resolve_output_path(args.plot_dir, output_base_dir)

    _, vmf_clip_metadata = base.load_checkpoint_state(vmf_clip_model_path)
    vmf_clip_image_target_confidence, vmf_clip_text_target_confidence = infer_vmf_clip_target_confidences(
        vmf_clip_model_path,
        vmf_clip_metadata,
        cli_shared=args.vmf_clip_target_confidence,
        cli_image=args.vmf_clip_image_target_confidence,
        cli_text=args.vmf_clip_text_target_confidence,
    )

    score_configs_openclip = make_score_configs("openclip", norm_alphas)
    score_configs_vmf = make_score_configs("vmf_clip", norm_alphas)
    embedding_cache_dir = Path(args.embedding_cache_dir) if args.embedding_cache_dir else None

    openclip_datasets = evaluate_model_on_dataset(
        model_kind="openclip",
        source_path=OPENCLIP_SRC,
        model_path=openclip_model_path,
        model_name_cli=args.openclip_model_name,
        args=args,
        image_target_confidence=None,
        text_target_confidence=None,
        score_configs=score_configs_openclip,
        embedding_cache_dir=embedding_cache_dir,
    )
    vmf_clip_datasets = evaluate_model_on_dataset(
        model_kind="vmf_clip",
        source_path=VMF_CLIP_SRC,
        model_path=vmf_clip_model_path,
        model_name_cli=args.vmf_clip_model_name,
        args=args,
        image_target_confidence=vmf_clip_image_target_confidence,
        text_target_confidence=vmf_clip_text_target_confidence,
        score_configs=score_configs_vmf,
        embedding_cache_dir=embedding_cache_dir,
    )

    results_by_model = {"openclip": openclip_datasets, "vmf_clip": vmf_clip_datasets}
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

    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = plot_selective_curves(plot_dir, aggregate_results)
    selective_summary_rows = build_selective_summary_rows(aggregate_results)
    retrieval_summary_rows = build_retrieval_summary_rows(results_by_model)

    output_payload = {
        "openclip_model_path": str(openclip_model_path),
        "vmf_clip_model_path": str(vmf_clip_model_path),
        "vmf_clip_image_target_confidence": vmf_clip_image_target_confidence,
        "vmf_clip_text_target_confidence": vmf_clip_text_target_confidence,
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
        "dataset", "direction", "model", "retrieval_score", "confidence_signal", "trials",
        "R@1@100%", "R@1@100%_std", "R@5@100%", "R@5@100%_std", "R@10@100%", "R@10@100%_std", "MRR@100%", "MRR@100%_std",
        "R@1@50%", "R@1@50%_std", "R@5@50%", "R@5@50%_std", "R@10@50%", "R@10@50%_std", "MRR@50%", "MRR@50%_std",
        "R@1@20%", "R@1@20%_std", "R@5@20%", "R@5@20%_std", "R@10@20%", "R@10@20%_std", "MRR@20%", "MRR@20%_std",
        "R@1@10%", "R@1@10%_std", "R@5@10%", "R@5@10%_std", "R@10@10%", "R@10@10%_std", "MRR@10%", "MRR@10%_std",
        "sAUC@1", "sAUC@5", "sAUC@10", "sAUC_MRR",
    ]
    retrieval_fieldnames = ["dataset", "direction", "model", "retrieval_score", "R@1", "R@5", "R@10", "MRR", "MedianRank"]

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
