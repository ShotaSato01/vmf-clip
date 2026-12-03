#!/usr/bin/env python3
"""Encode a CC3M subset with a frozen OpenCLIP baseline once, so ProbVLM adapters can be trained
from cached embeddings (Appendix H; 512k training pairs + 12k validation pairs per seed).

Stores L2-normalized image/text embeddings (fp16) -- the same inputs the ProbVLM adapters see in
table2_confidence_benchmark (payload["image_mu"], payload["text_mu"]).

Usage (repo root):
  CUDA_VISIBLE_DEVICES=0 python baselines/probvlm/encode_cc3m_embeddings.py --seed 0 --train-pairs 512000
Input:  $VMF_CLIP_OPENCLIP_SEED_CKPT, $VMF_CLIP_DATA_ROOT/cc3m/cc3m-{train,validation}-*.tar
Output: $VMF_CLIP_PROB_BASELINES_DIR/probvlm/cc3m_{train,validation}_emb_seed{S}.pt (~1 GB for train)
"""
from __future__ import annotations

import argparse
import glob
import io
import sys
import tarfile
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_common as E  # noqa: E402
import table1_ablation as ab  # noqa: E402
from norm_analysis import VMF_CLIP_SRC as SRC  # noqa: E402  (OpenCLIP checkpoints load through the fork)

OUT = E.RESULTS / "probvlm"


class TarPairs(IterableDataset):
    def __init__(self, tars, preprocess):
        self.tars, self.preprocess = tars, preprocess

    def __iter__(self):
        info = get_worker_info()
        tars = self.tars if info is None else self.tars[info.id::info.num_workers]
        for tpath in tars:
            with tarfile.open(tpath) as tf:
                members = {m.name: m for m in tf.getmembers()}
                for stem in sorted({Path(k).stem for k in members if k.endswith(".jpg")}):
                    jm, tm = members.get(stem + ".jpg"), members.get(stem + ".txt")
                    if jm is None or tm is None:
                        continue
                    try:
                        img = Image.open(io.BytesIO(tf.extractfile(jm).read())).convert("RGB")
                        cap = tf.extractfile(tm).read().decode("utf-8").strip()
                    except Exception:
                        continue
                    if cap:
                        yield self.preprocess(img), cap


@torch.no_grad()
def encode(model, tokenizer, preprocess, tars, max_pairs, batch, workers, device):
    loader = DataLoader(TarPairs(tars, preprocess), batch_size=batch, num_workers=workers,
                        collate_fn=lambda b: (torch.stack([x[0] for x in b]), [x[1] for x in b]))
    imgs, txts, n = [], [], 0
    for images, caps in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            zi = model.encode_image(images.to(device), normalize=False).float()
            zt = model.encode_text(tokenizer(caps).to(device), normalize=False).float()
        imgs.append(torch.nn.functional.normalize(zi, dim=-1).half().cpu())
        txts.append(torch.nn.functional.normalize(zt, dim=-1).half().cpu())
        n += images.shape[0]
        if len(imgs) % 100 == 0:
            print(f"  {n} pairs", flush=True)
        if n >= max_pairs:
            break
    return torch.cat(imgs)[:max_pairs], torch.cat(txts)[:max_pairs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-pairs", type=int, default=512000)
    ap.add_argument("--val-pairs", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    device = torch.device("cuda")
    ckpt = Path(E.OPENCLIP_CKPT.format(seed=args.seed))
    OUT.mkdir(parents=True, exist_ok=True)
    model, tokenizer, preprocess, _, _, _ = ab.load_model(
        source_path=SRC, model_path=ab.resolve_checkpoint_path(str(ckpt)), model_name_cli=None, device=device)
    model.eval()
    for split, n in (("validation", args.val_pairs), ("train", args.train_pairs)):
        tars = sorted(glob.glob(str(E.DATA_ROOT / "cc3m" / f"cc3m-{split}-*.tar")))
        if split == "train":
            # spread the subset over the whole training set rather than the first shards
            tars = tars[:: max(1, len(tars) // 160)]
        print(f"[{split}] {len(tars)} shards -> up to {n} pairs", flush=True)
        img, txt = encode(model, tokenizer, preprocess, tars, n, args.batch, args.workers, device)
        torch.save({"image_mu": img, "text_mu": txt, "ckpt": str(ckpt)},
                   OUT / f"cc3m_{split}_emb_seed{args.seed}.pt")
        print(f"[{split}] saved {img.shape[0]} pairs", flush=True)


if __name__ == "__main__":
    main()
