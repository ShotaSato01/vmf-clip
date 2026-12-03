#!/usr/bin/env python3
"""Appendix C "Zero-Shot Classification" (Table Ap. zeroshot).

Zero-shot top-1 accuracy of OpenCLIP and vMF-CLIP (ViT-B/32, CC3M, seeds 0/1/2) on CIFAR-10,
CIFAR-100, STL-10, Food-101 and EuroSAT with one prompt template per dataset
(lib/zeroshot_datasets.py). Each encoder is scored with cosine and with PPK (kappa from Eq. 1,
c0 = 0.3, held-out CC3M reference norms from results/calibration/; vMF-CLIP's native score,
OpenCLIP post hoc). "Mean" is the five-dataset mean per seed, then mean +- sd over seeds.

Inputs: epoch-30 checkpoints (VMF_CLIP_SEED_CKPT / VMF_CLIP_OPENCLIP_SEED_CKPT), anchors from
reproduce/prepare.py, datasets under $VMF_CLIP_DATA_ROOT (downloaded by torchvision if absent).
Output: outputs/train_calib/camera_ready/zeroshot_per_seed.csv (skipped when it exists;
--force recomputes).

Usage (repo root): python reproduce/appendix_c_zeroshot.py [--force]
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import camera_ready_cache as cr  # noqa: E402
import zeroshot_datasets as zs  # noqa: E402

PER_SEED = cr.OUT / "zeroshot_per_seed.csv"
ROWS = (("openclip", "cosine"), ("openclip", "ppk"), ("vmf_clip", "cosine"), ("vmf_clip", "ppk"))


class Examples(Dataset):
    def __init__(self, examples, preprocess):
        self.examples, self.preprocess = examples, preprocess

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        img, label = self.examples[i]
        if isinstance(img, (str, Path)):
            img = Image.open(img)
        return self.preprocess(img.convert("RGB")), int(label)


@torch.no_grad()
def encode_images(model, loader):
    zs_, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=cr.DEVICE.type == "cuda"):
            z = model.encode_image(x.to(cr.DEVICE), normalize=False).float()
        zs_.append(z)
        ys.append(y)
    return torch.cat(zs_), torch.cat(ys).to(cr.DEVICE)


@torch.no_grad()
def encode_classes(model, tokenizer, classnames, template):
    return torch.stack([model.encode_text(tokenizer([template.format(c)]).to(cr.DEVICE), normalize=False).float()[0]
                        for c in classnames])


def compute():
    data = {}
    for name in zs.DATASETS:
        data[name] = zs.load(name)
        print(f"{name}: {len(data[name][0])} images, {len(data[name][1])} classes", flush=True)
    rows = []
    for seed in cr.SEEDS:
        for encoder in ("openclip", "vmf_clip"):
            ckpt = cr.CKPT_TEMPLATE[encoder].format(seed=seed)
            model, tokenizer, preprocess, _, _, _ = cr.ab.load_model(
                source_path=cr.ROOT / "vMF_CLIP" / "src", model_path=cr.ab.resolve_checkpoint_path(ckpt),
                model_name_cli=None, device=cr.DEVICE)
            model.eval()
            ir, tr = cr.train_ref(encoder, seed)
            for name, (examples, classnames, template) in data.items():
                loader = DataLoader(Examples(examples, preprocess), batch_size=512, num_workers=12)
                zi, y = encode_images(model, loader)
                zt = encode_classes(model, tokenizer, classnames, template)
                mi, mt = torch.nn.functional.normalize(zi, dim=-1), torch.nn.functional.normalize(zt, dim=-1)
                ki = cr.ab.norm_to_kappa(zi.norm(dim=-1), ir, c0=cr.C0, d=cr.DIM)
                kt = cr.ab.norm_to_kappa(zt.norm(dim=-1), tr, c0=cr.C0, d=cr.DIM)
                for score in ("cosine", "ppk"):
                    S = mi @ mt.T if score == "cosine" else cr.ppk_vmf_logits(mi, mt, ki, kt)
                    top5 = S.topk(min(5, S.shape[1]), dim=1).indices
                    rows.append({"dataset": name, "encoder": encoder, "score": score, "seed": seed,
                                 "top1": float((top5[:, 0] == y).float().mean()),
                                 "top5": float((top5 == y[:, None]).any(1).float().mean())})
                print(f"  seed{seed} {encoder} {name}: "
                      + " ".join(f"{r['score']}={r['top1']:.4f}" for r in rows[-2:]), flush=True)
            del model
            torch.cuda.empty_cache() if cr.DEVICE.type == "cuda" else None
    cr.write_csv(PER_SEED, rows)


def report():
    agg = defaultdict(dict)
    for r in cr.read_csv(PER_SEED):
        agg[(r["encoder"], r["score"], r["dataset"])][int(r["seed"])] = float(r["top1"])
    print("\n=== Table Ap. zeroshot: zero-shot top-1 accuracy (mean over 3 seeds; Mean = mean±sd of the "
          "per-seed 5-dataset means) ===")
    print(f"{'Encoder / score':20s}" + "".join(f"{d:>10s}" for d in zs.DATASETS) + f"{'Mean':>16s}")
    for enc, sc in ROWS:
        cells = [np.mean(list(agg[(enc, sc, d)].values())) for d in zs.DATASETS]
        per_seed = [np.mean([agg[(enc, sc, d)][s] for d in zs.DATASETS]) for s in cr.SEEDS]
        print(f"{enc + ' / ' + sc:20s}" + "".join(f"{c:>10.3f}" for c in cells)
              + f"{np.mean(per_seed):>10.3f}±{np.std(per_seed, ddof=1):.3f}")
    sd = np.std(list(agg[("openclip", "cosine", "cifar10")].values()), ddof=1)
    print(f"(OpenCLIP cosine CIFAR-10 seed sd: {sd:.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="recompute even if the per-seed CSV exists")
    args = ap.parse_args()
    if cr.need_compute([PER_SEED], args.force):
        compute()
    report()


if __name__ == "__main__":
    main()
