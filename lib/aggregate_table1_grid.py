#!/usr/bin/env python3
"""Combine per-config retrieval_score_ablation CSVs (vMF-CLIP ci/ct grid) into one
Table1-style CSV keyed by (ci, ct) config instead of seed.

Expects per-config selective-retrieval outputs under
outputs/retrieval_selective_Open_CLIP_vs_vmf_clip_ci*_ct*/ (produced by
selective_retrieval_grid.py with --output-dir-label ciXX_ctYY).
Writes outputs/aggregate_vmf_clip/table1_ablation_full_grid.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = REPO_ROOT / "outputs"

DATASET_LABEL = {"coco": "coco", "flickr": "flickr30k", "wit": "wit"}
SCORE_LABEL = {
    ("openclip", "cosine"): ("OpenCLIP", "Cosine"),
    ("vmf_clip", "cosine"): ("vMF-CLIP", "Cosine"),
    ("vmf_clip", "ppk"): ("vMF-CLIP", "PPK"),
    ("vmf_clip", "ppk_shuffled_kappa"): ("vMF-CLIP", "PPK-shuffled-kappa"),
    ("vmf_clip", "ppk_fixed_kappa"): ("vMF-CLIP", "PPK-constant-kappa"),
}

GRID_LABELS = {"01", "03", "05", "07", "09"}


def conf_label_to_value(label: str) -> float | None:
    try:
        return int(label) / 10.0
    except ValueError:
        return None


def main() -> None:
    rows: dict[tuple, dict] = {}
    for d in sorted(OUTPUTS.glob("retrieval_selective_Open_CLIP_vs_vmf_clip_ci*_ct*")):
        conf = d.name.replace("retrieval_selective_Open_CLIP_vs_vmf_clip_", "")
        try:
            ci_label, ct_label = conf.replace("ci", "").split("_ct")
        except ValueError:
            continue
        if ci_label not in GRID_LABELS or ct_label not in GRID_LABELS:
            continue
        ci = conf_label_to_value(ci_label)
        ct = conf_label_to_value(ct_label)
        candidates = sorted(d.glob("results*retrieval_score_ablation*.csv"))
        if not candidates:
            continue
        csv_path = candidates[0]
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                key = (r["model"], r["retrieval_score"])
                if key not in SCORE_LABEL:
                    continue
                encoder, score = SCORE_LABEL[key]
                dataset = DATASET_LABEL.get(r["dataset"], r["dataset"])
                row_key = (conf, dataset, encoder, score)
                row = rows.setdefault(row_key, {
                    "config": conf, "ci": ci, "ct": ct,
                    "Dataset": dataset, "Encoder": encoder, "Score": score,
                })
                direction = r["direction"]
                r1 = float(r["R@1"])
                r10 = float(r["R@10"])
                if direction == "i2t":
                    row["I2T_R@1"] = round(r1, 4)
                    row["I2T_R@10"] = round(r10, 4)
                elif direction == "t2i":
                    row["T2I_R@1"] = round(r1, 4)
                    row["T2I_R@10"] = round(r10, 4)

    out_rows = list(rows.values())
    out_rows.sort(key=lambda r: (r["ci"], r["ct"], r["Dataset"], r["Encoder"], r["Score"]))

    out_path = OUTPUTS / "aggregate_vmf_clip" / "table1_ablation_full_grid.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["config", "ci", "ct", "Dataset", "Encoder", "Score", "I2T_R@1", "I2T_R@10", "T2I_R@1", "T2I_R@10"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    configs = sorted({r["config"] for r in out_rows})
    print(f"Wrote {len(out_rows)} rows for {len(configs)} configs to {out_path}")


if __name__ == "__main__":
    main()
