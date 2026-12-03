#!/usr/bin/env python3
"""Control for the PCME++ comparison: continue training our CC3M OpenCLIP baseline with EXACTLY the
optimization schedule of pcmepp_finetune.py (same extra budget), but with the standard CLIP
contrastive loss and no PCME++ components (no uncertainty branches, no CSD loss, no MSDA, no size
augmentation). Separates "PCME++ objective" from "more training".

Schedule (identical to pcmepp_finetune.py): AdamP lr 5e-4 / wd 1e-4 (logit scale: wd 0), layer-wise
decay 0.7, image backbone x0.01, text backbone x0.1, image backbone frozen for epochs 0-1, loss
warm-up during epoch 2, LR x0.1 from epoch 15, SWA from epoch 16, grad clip 2, fp32,
25 epochs x 4,623 steps x batch 128 (= 25 COCO-size epochs) streamed from CC3M.

Also evaluates the final SWA model on COCO / Flickr30k / WIT-EN (R@1/5/10 and top-1 verification
AUROC of entropy / margin / top-1 score under cosine retrieval).

Usage (repo root): CUDA_VISIBLE_DEVICES=0 python baselines/pcmepp/openclip_continue.py --seed 0 [--eval-only]
Input:  $VMF_CLIP_OPENCLIP_SEED_CKPT (default logs/openclip_vit_b32_cc3m_baseline_seed{seed}/checkpoints/epoch_30.pt)
Output: $VMF_CLIP_PROB_BASELINES_DIR/pcmepp/openclip_continue/seed{seed}/{final_swa.pt, train_log.jsonl, eval.json}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from timm.optim import AdamP
from torch.optim.swa_utils import AveragedModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "Open_CLIP" / "src"))  # bundled, unmodified open_clip
sys.path.insert(0, str(HERE.parent))
import open_clip  # noqa: E402
import webdataset as wds  # noqa: E402

import eval_common as E  # noqa: E402

# Same constants as pcmepp_finetune.py (copied, not imported: importing it would load pcmepp_main,
# which patches open_clip to attach PCME++ heads).
EPOCHS, STEPS_PER_EPOCH, BATCH = 25, 591753 // 128, 128
LR, WD, LLRD, IMG_DECAY, TXT_DECAY, CLIP_NORM = 5e-4, 1e-4, 0.7, 0.01, 0.1, 2.0
FREEZE_EPOCHS, SWA_START, LR_DROP_EPOCH = 2, 16, 15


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

OUT = E.RESULTS / "pcmepp" / "openclip_continue"


def param_groups(model):
    groups, assigned = [], set()

    def add(params, lr, wd=WD):
        params = [p for p in params if id(p) not in assigned]
        for p in params:
            assigned.add(id(p))
        if params:
            groups.append({"params": params, "lr": lr, "weight_decay": wd, "base_lr": lr})

    add([model.logit_scale], LR, wd=0.0)  # the only non-backbone trainable parameter of CLIP
    for blocks, base in ((model.visual.transformer.resblocks, LR * IMG_DECAY), (model.transformer.resblocks, LR * TXT_DECAY)):
        for i, blk in enumerate(blocks):
            add(blk.parameters(), base * LLRD ** (12 - i))
    add([p for n, p in model.named_parameters() if n.startswith("visual.")], LR * IMG_DECAY)
    add([p for n, p in model.named_parameters() if n.split(".")[0] in
         ("token_embedding", "positional_embedding", "ln_final", "text_projection")], LR * TXT_DECAY)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    return groups


def clip_loss(model, images, text):
    fi = F.normalize(model.encode_image(images), dim=-1)
    ft = F.normalize(model.encode_text(text), dim=-1)
    logits = model.logit_scale.exp().clamp(max=100) * fi @ ft.T
    tgt = torch.arange(len(fi), device=fi.device)
    return (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt)) / 2


def train(seed, steps_per_epoch=STEPS_PER_EPOCH, epochs=EPOCHS):
    torch.manual_seed(seed); np.random.seed(seed)
    out = OUT / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    model, pre_train, _ = open_clip.create_model_and_transforms("ViT-B-32", device=dev)
    ck = torch.load(E.OPENCLIP_CKPT.format(seed=seed), map_location="cpu", weights_only=False)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ck["state_dict"].items()})
    tok = open_clip.get_tokenizer("ViT-B-32")
    groups = param_groups(model)
    opt = AdamP(groups, lr=LR, weight_decay=WD)
    img_backbone = [p for n, p in model.named_parameters() if n.startswith("visual.")]
    loader = cc3m_loader(pre_train, tok, seed)
    swa, log = None, open(out / "train_log.jsonl", "a")
    for epoch in range(epochs):
        frozen = epoch < FREEZE_EPOCHS
        for p in img_backbone:
            p.requires_grad_(not frozen)
        factor = 1.0 if epoch < LR_DROP_EPOCH else 0.1
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * factor
        model.train()
        t0, run = time.time(), []
        for step in range(steps_per_epoch):
            images, text = next(loader)
            loss = clip_loss(model, images.to(dev, non_blocking=True), text.to(dev, non_blocking=True))
            run.append(loss.item())
            if epoch == FREEZE_EPOCHS:
                loss = loss * (step + 1) / steps_per_epoch
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], CLIP_NORM)
            opt.step()
            if (step + 1) % 500 == 0:
                rec = {"epoch": epoch, "step": step + 1, "loss": float(np.mean(run[-500:])),
                       "logit_scale": float(model.logit_scale.exp()), "it_s": (step + 1) / (time.time() - t0),
                       "frozen": frozen, "lr_factor": factor}
                log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
        if epoch >= SWA_START:
            swa = AveragedModel(model) if swa is None else swa
            if epoch > SWA_START:
                swa.update_parameters(model)
    final = swa.module if swa is not None else model
    torch.save({"state_dict": final.state_dict(), "epoch": epochs, "swa": swa is not None}, out / "final_swa.pt")
    return final


@torch.no_grad()
def evaluate(model, seed):
    from torch.utils.data import DataLoader
    dev = E.DEVICE
    model.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    _, _, pre = open_clip.create_model_and_transforms("ViT-B-32")
    gamma = float(model.logit_scale.exp().clamp(max=100))
    rows = []
    for label, records, caps, pos in E.eval_pools():
        mi = torch.cat([F.normalize(model.encode_image(x.to(dev)).float(), dim=-1)
                        for x in DataLoader(E.RetrievalImageDataset(records, pre), batch_size=256, num_workers=12)])
        mt = torch.cat([F.normalize(model.encode_text(tok(list(caps[s:s + 512])).to(dev)).float(), dim=-1)
                        for s in range(0, len(caps), 512)])
        for direction, q, c in (("i2t", mi, mt), ("t2i", mt, mi)):
            d = E.details(q @ c.T, pos[direction], gamma)
            r = d["rank"]
            row = {"seed": seed, "dataset": label, "direction": direction,
                   "R@1": float((r <= 1).float().mean()), "R@5": float((r <= 5).float().mean()),
                   "R@10": float((r <= 10).float().mean())}
            top1 = d["top1"].to(dev)
            for name, v in (("neg_entropy", -d["H"]), ("margin", d["margin"]),
                            ("top1_score", (q * c[top1]).sum(1).cpu())):
                row[f"auroc_{name}"] = E.binary_auroc(v.float().cpu(), r == 1)
            rows.append(row)
    (OUT / f"seed{seed}" / "eval.json").write_text(json.dumps(rows, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps-per-epoch", type=int, default=STEPS_PER_EPOCH)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--eval-only", action="store_true", help="evaluate an existing final_swa.pt")
    args = ap.parse_args()
    if args.eval_only:
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", device=E.DEVICE)
        ck = torch.load(OUT / f"seed{args.seed}" / "final_swa.pt", map_location="cpu", weights_only=False)
        model.load_state_dict({k.removeprefix("module."): v for k, v in ck["state_dict"].items()})
    else:
        model = train(args.seed, args.steps_per_epoch, args.epochs)
    rows = evaluate(model, args.seed)
    for k in ("R@10", "auroc_neg_entropy"):
        for d in ("i2t", "t2i"):
            print(k, d, np.mean([r[k] for r in rows if r["direction"] == d]))


if __name__ == "__main__":
    main()
