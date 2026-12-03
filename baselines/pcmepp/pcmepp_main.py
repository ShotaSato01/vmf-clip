#!/usr/bin/env python3
"""PCME++ (Chun, ICLR'24) on OpenCLIP ViT-B/32 towers: model / loss glue shared by pcmepp_finetune.py
(the Appendix H run) and eval_pcmepp.py. Run as a script it trains PCME++ FROM SCRATCH under the paper's
CC3M / ViT-B/32 / 30-epoch / batch-128 OpenCLIP recipe (the attempt that collapsed / diverged, Appendix H).

Method = official PCME++ (github.com/naver-ai/pcmepp @ official/COMMIT, configs/pcmepp.yaml).
The following files are copied VERBATIM from the official repo into ./official/ by fetch_official.sh:
  gpo.py (GPO pooling), augmentation.py (Mixup/CutMix), pcmepp.py (ClosedFormSampledDistanceLoss)
Re-implemented here following the official CLIP-backbone code (models/img_encoder.py,
models/txt_encoder.py, modules/clip/model.py, datasets.py), with the official config values:
  * towers: OpenCLIP ViT-B/32 image / text transformers (initialized from the CC3M OpenCLIP baseline by
    pcmepp_finetune.py, random in from-scratch mode)
  * n_unc_layers=1: an uncertainty block branches from the input of the last block of each tower
  * mean = l2norm(GPO(Linear(tokens_after_last_block)))  (text: after ln_final), embed_size=1024
  * log sigma^2 = GPO(Linear(uncertainty_tokens)), sigma_ln_init=null (no LN), bias init 0
  * image size augmentation 0.2 (per-sample token dropping before GPO, VSE-infty style)
  * text size augmentation 0.2 (mask 50% / random token 10% / delete 40%), training only
  * MSDA: mixup=2, cutmix=2, prob=1, switch=0.5, mode=elem, mix_batch_ratio=0.25,
    smoothing=1e-4, active for epochs < 30 (= all of our 30 epochs)
  * loss: official CSD loss, init shift=5, negative_scale=5, vib_beta=1e-4, smoothness_alpha=0.1
From-scratch mode (`python pcmepp_main.py <open_clip_train args>`) differs from the official recipe in:
  * from-scratch training on CC3M with AdamW 5e-4 / cosine / 10k warmup, batch 128, 30 epochs,
    instead of fine-tuning a pretrained CLIP on COCO with AdamP, layer-wise LR decay, backbone
    freezing and SWA (fine-tuning-specific schedule).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# the bundled, unmodified open_clip (same tree that trains the OpenCLIP baseline)
sys.path.insert(0, str(HERE.parents[1] / "Open_CLIP" / "src"))
if not (HERE / "official" / "pcmepp.py").exists():
    raise ImportError(f"{HERE}/official/ is missing: run fetch_official.sh first (see README.md)")
from official.augmentation import Mixup  # noqa: E402  (verbatim)
from official.gpo import GPO  # noqa: E402  (verbatim)
from official.pcmepp import ClosedFormSampledDistanceLoss  # noqa: E402  (verbatim)

import open_clip  # noqa: E402
from open_clip.task import CLIPTask  # noqa: E402

EMBED = 1024
CFG = dict(img_size_augment=0.2, txt_size_augment=0.2, txt_masking=0.5, txt_erasing=0.1,
           mixup=2.0, cutmix=2.0, mixup_prob=1.0, switch_prob=0.5, mode="elem", mix_batch_ratio=0.25,
           mixup_smoothing=1e-4, mixup_off_epoch=30, vib_beta=1e-4, smoothness_alpha=0.1,
           sigma_ln_init=None)  # official config: null; the encoder-class default is 0.01


def l2norm(x, dim=-1):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-12)


def fresh_block(block):
    """Same architecture as the given residual block, re-initialized (official unc. blocks are new)."""
    import copy
    b = copy.deepcopy(block)
    for m in b.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
    for name, p in b.named_parameters():
        if "in_proj_weight" in name:
            nn.init.normal_(p, std=0.02)
    return b


def xavier_fc(d_in, d_out):
    fc = nn.Linear(d_in, d_out)
    r = np.sqrt(6.0) / np.sqrt(d_in + d_out)
    fc.weight.data.uniform_(-r, r)
    fc.bias.data.fill_(0)
    return fc


class PCMEppHeads(nn.Module):
    def __init__(self, model):
        super().__init__()
        vw, tw = model.visual.transformer.width, model.transformer.width
        self.img_unc_block = fresh_block(model.visual.transformer.resblocks[-1])
        self.txt_unc_block = fresh_block(model.transformer.resblocks[-1])
        self.img_fc, self.img_std_fc = xavier_fc(vw, EMBED), xavier_fc(vw, EMBED)
        self.txt_fc, self.txt_std_fc = xavier_fc(tw, EMBED), xavier_fc(tw, EMBED)
        self.img_gpo, self.img_std_gpo = GPO(32, 32), GPO(32, 32)
        self.txt_gpo, self.txt_std_gpo = GPO(32, 32), GPO(32, 32)
        ln = CFG["sigma_ln_init"]
        self.img_std_ln = nn.LayerNorm(EMBED) if ln is not None else nn.Identity()
        self.txt_std_ln = nn.LayerNorm(EMBED) if ln is not None else nn.Identity()
        if ln is not None:
            for m in (self.img_std_ln, self.txt_std_ln):
                nn.init.constant_(m.weight, ln); nn.init.constant_(m.bias, 0.0)
        self.criterion = ClosedFormSampledDistanceLoss(
            init_shift=5, init_negative_scale=5, vib_beta=CFG["vib_beta"],
            smoothness_alpha=CFG["smoothness_alpha"], prob_distance="csd")


def image_size_augment(mean_t, std_t, p):
    """Official forward_base token dropping (img_encoder.py, EncoderClipImageFull)."""
    n, L, _ = mean_t.shape
    new_m, new_s, lengths = [], [], []
    for i in range(n):
        prob = np.random.rand()
        if prob > p:
            keep = np.where(np.random.rand(L) > p * prob)[0]
            if len(keep) == L:
                new_m.append(mean_t[i]); new_s.append(std_t[i]); lengths.append(L)
            else:
                pad = torch.zeros(L - len(keep), mean_t.shape[-1], device=mean_t.device, dtype=mean_t.dtype)
                idx = torch.as_tensor(keep, device=mean_t.device)
                new_m.append(torch.cat([mean_t[i][idx], pad])); new_s.append(torch.cat([std_t[i][idx], pad]))
                lengths.append(len(keep))
        else:
            new_m.append(mean_t[i]); new_s.append(std_t[i]); lengths.append(L)
    return torch.stack(new_m), torch.stack(new_s), torch.tensor(lengths, device=mean_t.device)


def text_size_augment(text, vocab_size, mask_id, p=0.2, masking=0.5, erasing=0.1):
    """Official process_caption_vit (datasets.py) applied to OpenCLIP token ids (SOT ... EOT pad)."""
    out = torch.zeros_like(text)
    for i, row in enumerate(text.tolist()):
        eot = int(np.argmax(row))
        sot, body, eot_id = row[0], row[1:eot], row[eot]
        new = []
        for tok in body:
            prob = random.random()
            if prob < p:
                prob /= p
                if prob < masking:
                    new.append(mask_id)
                elif prob < masking + erasing:
                    new.append(random.randrange(vocab_size))
                # else: delete
            else:
                new.append(tok)
        seq = ([sot] + new + [eot_id])[: text.shape[1]]
        seq[-1] = eot_id
        out[i, : len(seq)] = torch.tensor(seq)
    return out


def encode_image(model, image, train):
    h = model.pcmepp
    v = model.visual
    x = v._embeds(image)
    blocks = v.transformer.resblocks
    for b in blocks[:-1]:
        x = b(x)
    std_t = h.img_unc_block(x)
    mean_t = blocks[-1](x)
    mean_t, std_t = h.img_fc(mean_t), h.img_std_fc(std_t)
    if train:
        mean_t, std_t, lengths = image_size_augment(mean_t, std_t, CFG["img_size_augment"])
    else:
        lengths = torch.full((x.shape[0],), x.shape[1], device=x.device)
    mean, _ = h.img_gpo(mean_t, lengths)
    std, _ = h.img_std_gpo(std_t, lengths)
    return l2norm(mean), h.img_std_ln(std)


def encode_text(model, text):
    h = model.pcmepp
    cast = model.transformer.get_cast_dtype()
    x = model.token_embedding(text).to(cast) + model.positional_embedding.to(cast)
    blocks = model.transformer.resblocks
    for b in blocks[:-1]:
        x = b(x, attn_mask=model.attn_mask)
    std_t = h.txt_unc_block(x, attn_mask=model.attn_mask)
    mean_t = model.ln_final(blocks[-1](x, attn_mask=model.attn_mask))
    lengths = text.argmax(dim=-1) + 1  # SOT .. EOT inclusive (official `lengths`)
    mean, _ = h.txt_gpo(h.txt_fc(mean_t), lengths)
    std, _ = h.txt_std_gpo(h.txt_std_fc(std_t), lengths)
    return l2norm(mean), h.txt_std_ln(std)


def attach_pcmepp(model):
    model.pcmepp = PCMEppHeads(model).to(next(model.parameters()).device)
    tok = open_clip.get_tokenizer("ViT-B-32")
    model._pcme_mask_id = tok.encoder["M"] if hasattr(tok, "encoder") else 0
    model._pcme_vocab = model.vocab_size

    def forward(image=None, text=None):
        out = {"logit_scale": model.logit_scale.exp()}
        if image is not None:
            out["image_features"], out["image_logsig"] = encode_image(model, image, model.training)
        if text is not None:
            out["text_features"], out["text_logsig"] = encode_text(model, text)
        return out

    model.forward = forward
    return model


class PCMEppTask(CLIPTask):
    def __init__(self, model, **kw):
        super().__init__(model, default_loss=False, **kw)
        self.mixup = Mixup(mixup_alpha=CFG["mixup"], cutmix_alpha=CFG["cutmix"], cutmix_minmax=None,
                           prob=CFG["mixup_prob"], switch_prob=CFG["switch_prob"], mode=CFG["mode"],
                           label_smoothing=CFG["mixup_smoothing"], mix_batch_ratio=CFG["mix_batch_ratio"])

    def training_forward(self, batch):
        model = self.trainable_module
        images, text = batch["image"], batch["text"]
        n = len(images) - len(images) % 2
        images, text = images[:n], text[:n]
        text = text_size_augment(text, model._pcme_vocab, model._pcme_mask_id, CFG["txt_size_augment"],
                                 CFG["txt_masking"], CFG["txt_erasing"])
        images, matched, _ = self.mixup(images, torch.arange(n, device=images.device))
        out = model(image=images, text=text)
        img = {"mean": out["image_features"].float(), "std": out["image_logsig"].float()}
        cap = {"mean": out["text_features"].float(), "std": out["text_logsig"].float()}
        loss, loss_dict = model.pcmepp.criterion(img, cap, matched=matched.float())
        return {"pcmepp_loss": loss, "loss": loss, "logit_scale": out["logit_scale"],
                "shift": model.pcmepp.criterion.shift.detach(),
                "neg_scale": model.pcmepp.criterion.negative_scale.detach()}


_orig_create = open_clip.create_model_and_transforms


def create_model_and_transforms(*args, **kwargs):
    model, pre_train, pre_val = _orig_create(*args, **kwargs)
    return attach_pcmepp(model), pre_train, pre_val


def create_task(args, model, dist_model=None, naflex_data_config=None):
    return PCMEppTask(model, rank=args.rank, world_size=args.world_size)


open_clip.create_model_and_transforms = create_model_and_transforms
open_clip.create_task = create_task

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--sigma-ln-init" in argv:  # launcher-only option, stripped before open_clip_train parses args
        i = argv.index("--sigma-ln-init")
        CFG["sigma_ln_init"] = float(argv[i + 1])
        del argv[i:i + 2]
    from open_clip_train.main import main
    main(argv)
