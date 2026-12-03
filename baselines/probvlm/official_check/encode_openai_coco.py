#!/usr/bin/env python3
"""Precompute frozen OpenAI CLIP ViT-B/32 features for the official-setting ProbVLM sanity check.

train: all COCO train2017 image-caption pairs (captions_train2017.json)
val:   the paper's COCO val2017 retrieval set (5,000 images / 25,014 captions, same order as the
       shared loaders), so that the same top-1 correctness labels are used.
Stores unit-norm features and the model's logit_scale (official CLIP_Net multiplies image
features by it when loss_type='contrastive').

Usage (repo root): CUDA_VISIBLE_DEVICES=0 python baselines/probvlm/official_check/encode_openai_coco.py
Needs $VMF_CLIP_DATA_ROOT/coco/train2017/ + coco/annotations/captions_train2017.json (COCO 2017 train) and
downloads the OpenAI CLIP ViT-B/32 weights through open_clip.
Output: $VMF_CLIP_PROB_BASELINES_DIR/probvlm/official_check/openai_coco_features.pt
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "Open_CLIP" / "src"))  # bundled, unmodified open_clip
sys.path.insert(0, str(HERE.parents[1]))
import open_clip  # noqa: E402
import eval_common as E  # noqa: E402
from table1_ablation import RetrievalImageDataset  # noqa: E402

OUT = E.RESULTS / "probvlm" / "official_check"


class Paths(Dataset):
    def __init__(self, paths, pre):
        self.paths, self.pre = paths, pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.pre(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def enc_images(model, ds):
    out = []
    for x in DataLoader(ds, batch_size=512, num_workers=16):
        out.append(F.normalize(model.encode_image(x.cuda()).float(), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def enc_texts(model, tok, caps):
    out = []
    for s in range(0, len(caps), 1024):
        out.append(F.normalize(model.encode_text(tok(caps[s:s + 1024]).cuda()).float(), dim=-1).cpu())
    return torch.cat(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device="cuda")
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    ann = json.load(open(E.DATA_ROOT / "coco/annotations/captions_train2017.json"))
    id2file = {im["id"]: im["file_name"] for im in ann["images"]}
    ids = sorted(id2file)
    idx = {i: k for k, i in enumerate(ids)}
    caps, t2i = [], []
    for a in ann["annotations"]:
        caps.append(a["caption"].strip()); t2i.append(idx[a["image_id"]])
    train_img = enc_images(model, Paths([E.DATA_ROOT / "coco/train2017" / id2file[i] for i in ids], pre))
    train_txt = enc_texts(model, tok, caps)
    coco_arg = E.base.resolve_dataset_jobs("coco")[0][0]
    records = E.base.load_records(coco_arg, E.default_split_for_data(coco_arg))
    vcaps, i2t, vt2i = E.base.build_ground_truth(records)
    val_img = enc_images(model, RetrievalImageDataset(records, pre))
    val_txt = enc_texts(model, tok, list(vcaps))
    vt2i = torch.tensor([int(next(iter(x))) if hasattr(x, "__iter__") and not torch.is_tensor(x) else int(x) for x in vt2i])
    torch.save({"train_img": train_img, "train_txt": train_txt, "train_t2i": torch.tensor(t2i),
                "val_img": val_img, "val_txt": val_txt, "val_t2i": vt2i,
                "logit_scale": float(model.logit_scale.exp())}, OUT / "openai_coco_features.pt")
    print(len(ids), len(caps), val_img.shape, val_txt.shape, float(model.logit_scale.exp()))


if __name__ == "__main__":
    main()
