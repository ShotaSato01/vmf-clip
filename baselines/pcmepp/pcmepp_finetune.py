#!/usr/bin/env python3
"""PCME++ with the OFFICIAL fine-tuning recipe (github.com/naver-ai/pcmepp, configs/pcmepp.yaml),
starting from our CC3M-trained OpenCLIP ViT-B/32 baseline (seed s) instead of OpenAI CLIP, and
fine-tuning on CC3M instead of COCO (data and backbone matched to the paper's comparison).

Method components (heads, GPO, size augmentation, MSDA, CSD loss with VIB + pseudo-positives) come
from pcmepp_main.py (official files copied verbatim into ./official/ by fetch_official.sh). Recipe (official config):
  * AdamP (timm), lr 5e-4, weight decay 1e-4 (criterion params: 0), grad clip 2, fp32
  * layer-wise LR decay 0.7; image backbone x0.01, text backbone x0.1, heads x1;
    uncertainty blocks belong to the backbone groups with decay 0.7^(n_unc - 0)
  * 25 epochs; LR x1 for epochs 0-14 and x0.1 for epochs 15-24 (two ConstantLR stages)
  * image backbone frozen for epochs 0-1 (uncertainty block stays trainable); at epoch 2 the loss
    is linearly warmed up over the epoch (embedding_warmup_after_freeze)
  * SWA over the whole model from epoch 16, once per epoch; the SWA model is evaluated
  * uncertainty blocks: fresh, CLIP-style init (attn std w^-0.5, proj std w^-0.5 (2L)^-0.5, fc (2w)^-0.5)
Epoch length = the official COCO epoch (591,753 caption pairs / batch 128 = 4,623 steps), streamed
from the CC3M training shards.

Usage (repo root): CUDA_VISIBLE_DEVICES=0 python baselines/pcmepp/pcmepp_finetune.py --seed 0
Input:  $VMF_CLIP_OPENCLIP_SEED_CKPT (default logs/openclip_vit_b32_cc3m_baseline_seed{seed}/checkpoints/epoch_30.pt)
        $VMF_CLIP_DATA_ROOT/cc3m/cc3m-train-{0000..0575}.tar
Output: $VMF_CLIP_PROB_BASELINES_DIR/pcmepp/finetune/seed{seed}/{epoch_*.pt, final_swa.pt, train_log.jsonl}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import webdataset as wds
from timm.optim import AdamP
from torch.optim.swa_utils import AveragedModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import pcmepp_main as PM  # noqa: E402  (patches open_clip (attaches PCME++ heads) on import)
import open_clip  # noqa: E402
import eval_common as E  # noqa: E402  (paths only)

OUT = E.RESULTS / "pcmepp" / "finetune"
EPOCHS, STEPS_PER_EPOCH, BATCH = 25, 591753 // 128, 128
LR, WD, LLRD, IMG_DECAY, TXT_DECAY, CLIP_NORM = 5e-4, 1e-4, 0.7, 0.01, 0.1, 2.0
FREEZE_EPOCHS, SWA_START, LR_DROP_EPOCH = 2, 16, 15


def clip_style_init(block, width, layers=12):
    attn_std, proj_std, fc_std = width ** -0.5, width ** -0.5 * (2 * layers) ** -0.5, (2 * width) ** -0.5
    nn.init.normal_(block.attn.in_proj_weight, std=attn_std)
    nn.init.normal_(block.attn.out_proj.weight, std=proj_std)
    nn.init.normal_(block.mlp.c_fc.weight, std=fc_std)
    nn.init.normal_(block.mlp.c_proj.weight, std=proj_std)


def param_groups(model):
    groups, assigned = [], set()

    def add(params, lr, wd=WD):
        params = [p for p in params if id(p) not in assigned]
        for p in params:
            assigned.add(id(p))
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd, "base_lr": lr})

    h = model.pcmepp
    add(h.criterion.parameters(), LR, wd=0.0)
    for tower, prefix, blocks, unc, base in (
            ("image", "visual.", model.visual.transformer.resblocks, h.img_unc_block, LR * IMG_DECAY),
            ("text", None, model.transformer.resblocks, h.txt_unc_block, LR * TXT_DECAY)):
        add(unc.parameters(), base * LLRD ** 1)  # prob_backbone block 0 of n_unc=1
        for i, blk in enumerate(blocks):
            add(blk.parameters(), base * LLRD ** (12 - i))
        if tower == "image":
            add([p for n, p in model.named_parameters() if n.startswith("visual.")], base)
        else:
            add([p for n, p in model.named_parameters()
                 if n.split(".")[0] in ("token_embedding", "positional_embedding", "ln_final", "text_projection")], base)
    head_params = [p for n, p in h.named_parameters() if not n.startswith(("criterion", "img_unc_block", "txt_unc_block"))]
    add(head_params, LR)
    return groups


def cc3m_loader(preprocess, tokenizer, seed):
    urls = str(E.DATA_ROOT / "cc3m" / "cc3m-train-{0000..0575}.tar")
    pipe = (wds.WebDataset(urls, resampled=True, shardshuffle=True, handler=wds.warn_and_continue)
            .shuffle(10000, rng=__import__("random").Random(seed))
            .decode("pilrgb", handler=wds.warn_and_continue)
            .rename(image="jpg;png;jpeg;webp", text="txt")
            .map_dict(image=preprocess, text=lambda t: tokenizer(t)[0])
            .to_tuple("image", "text")
            .batched(BATCH, partial=False))
    return iter(wds.WebLoader(pipe, batch_size=None, num_workers=8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps-per-epoch", type=int, default=STEPS_PER_EPOCH)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    out = OUT / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    model, pre_train, _ = open_clip.create_model_and_transforms("ViT-B-32", device=dev)
    ck = torch.load(E.OPENCLIP_CKPT.format(seed=args.seed), map_location="cpu", weights_only=False)
    sd = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all(m.startswith("pcmepp.") for m in missing), (missing[:5], unexpected[:5])
    for blk, w in ((model.pcmepp.img_unc_block, model.visual.transformer.width),
                   (model.pcmepp.txt_unc_block, model.transformer.width)):
        clip_style_init(blk, w)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    task = PM.PCMEppTask(model)

    groups = param_groups(model)
    n_assigned = sum(len(g["params"]) for g in groups)
    trainable = [p for n, p in model.named_parameters() if not n.startswith("logit_scale")]
    assert n_assigned == len(trainable), (n_assigned, len(trainable))
    opt = AdamP(groups, lr=LR, weight_decay=WD)
    swa = None
    img_backbone = [p for n, p in model.named_parameters() if n.startswith("visual.")]
    loader = cc3m_loader(pre_train, tokenizer, args.seed)
    log = open(out / "train_log.jsonl", "a")

    for epoch in range(args.epochs):
        frozen = epoch < FREEZE_EPOCHS
        for p in img_backbone:
            p.requires_grad_(not frozen)
        factor = 1.0 if epoch < LR_DROP_EPOCH else 0.1
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * factor
        model.train()
        t0, run = time.time(), []
        for step in range(args.steps_per_epoch):
            images, text = next(loader)
            losses = task.training_forward({"image": images.to(dev, non_blocking=True), "text": text.to(dev, non_blocking=True)})
            loss = losses["loss"]
            if epoch == FREEZE_EPOCHS:  # official embedding_warmup_after_freeze
                loss = loss * (step + 1) / args.steps_per_epoch
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], CLIP_NORM)
            opt.step()
            run.append(float(losses["loss"]))
            if (step + 1) % 500 == 0:
                rec = {"epoch": epoch, "step": step + 1, "loss": float(np.mean(run[-500:])),
                       "shift": float(model.pcmepp.criterion.shift), "neg_scale": float(model.pcmepp.criterion.negative_scale),
                       "it_s": (step + 1) / (time.time() - t0), "frozen": frozen, "lr_factor": factor}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(rec, flush=True)
        if epoch >= SWA_START:
            if swa is None:
                swa = AveragedModel(model)
            else:
                swa.update_parameters(model)
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            torch.save({"state_dict": model.state_dict(), "epoch": epoch + 1}, out / f"epoch_{epoch + 1}.pt")
    final = swa.module if swa is not None else model
    torch.save({"state_dict": final.state_dict(), "epoch": args.epochs, "swa": swa is not None}, out / "final_swa.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
