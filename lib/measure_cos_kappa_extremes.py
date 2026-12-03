#!/usr/bin/env python3
"""Directional-similarity and concentration extremes for the c0=0.3 seed models.

For each seed model and each eval dataset (COCO / Flickr30k / WIT-EN), measure:

  - the global minimum of the cosine similarity matrix mu_img @ mu_txt.T
    (I2T and T2I share the matrix, so this is direction-agnostic),
  - the min/max per-sample kappa for both modalities, with
        c     = clamp(norm/(norm+beta), 0, 1-eps)             eps=1e-6
        kappa = c(d-c^2)/(1-c^2)      (Banerjee 2005)
        kappa = clamp(kappa, max=kappa_max)                   kappa_max=1e4
    under two calibrations: the paper's held-out CC3M reference norms
    (beta = CC3M-val mean norm * (1-c0)/c0, per modality; primary) and the
    per-evaluation-set means (robustness variant),
  - the EXACT per-pair monotonicity condition of Appendix B,
        cos(theta) >= -kappa_c / kappa_q,
    counted separately per query direction (I2T: q=image, c=text; T2I:
    q=text, c=image), together with the worst margin
    min over pairs of [cos + kappa_c/kappa_q], and
  - a conservative global surrogate: since -kappa_c/kappa_q <=
    -kappa_min/kappa_max < -0.5*kappa_min/kappa_max for every pair
    (kappa_min/max pooled over both modalities), any pair with
    cos > -0.5*kappa_min/kappa_max satisfies the condition; the count at or
    below this surrogate upper-bounds the per-pair violations.

Checkpoints come from $VMF_CLIP_SEED_CKPT (template with {seed}); CC3M
validation shards are read from $VMF_CLIP_DATA_ROOT/cc3m; results go to
$VMF_CLIP_RESULTS_DIR/cos_kappa_extremes.json.
"""
from __future__ import annotations
import sys, json, math
from pathlib import Path
import torch
import torch.nn.functional as F

import os

REPO = Path(__file__).resolve().parents[1]
VMF_CLIP_SRC = REPO / "vMF_CLIP" / "src"
OUT = Path(os.environ.get("VMF_CLIP_RESULTS_DIR", REPO / "outputs" / "cos_kappa_extremes"))
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DIM = 512
EPS = 1e-6
KAPPA_MAX = 1e4  # ClipLoss default, unchanged in clip_task wiring
C0 = float(os.environ.get("VMF_CLIP_C0", 0.3))
SEED_CKPT = os.environ.get(
    "VMF_CLIP_SEED_CKPT",
    str(REPO / "logs" / "vmf_clip_vit_b32_cc3m_c03_seed{seed}" / "checkpoints" / "epoch_30.pt"),
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(VMF_CLIP_SRC))
sys.path.insert(0, str(REPO / "reproduce"))
import vmf_clip as open_clip  # noqa: E402
import retrieval_base as base  # noqa: E402
from norm_analysis import default_split_for_data  # noqa: E402
from appendix_g import cc3m_mean_norms  # noqa: E402

DATA_ROOT = Path(os.environ.get("VMF_CLIP_DATA_ROOT", REPO / "data"))
DATASETS = [(str(DATA_ROOT / "coco"), "coco"),
            (str(DATA_ROOT / "nlphuji___flickr30k"), "flickr30k"),
            (str(DATA_ROOT / "wit"), "wit")]


def load_model(ckpt: Path):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m, _, pp = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=None, load_weights=False, output_dict=True)
    m.load_state_dict(ck["state_dict"], strict=False)
    m.to(DEVICE).eval()
    return m, pp, open_clip.get_tokenizer("ViT-B-32")


def _to_pil(record):
    """Robust image extraction (mirrors the ablation script's extract_image_like)."""
    from io import BytesIO
    from PIL import Image
    try:
        img = base.extract_image(record)
    except Exception:
        img = None
    if img is None and isinstance(record, dict):
        for key in ("image", "img", "jpg"):
            if key in record:
                img = record[key]
                break
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB")
    if isinstance(img, dict):
        if isinstance(img.get("bytes"), bytes):
            return Image.open(BytesIO(img["bytes"])).convert("RGB")
        if img.get("path"):
            return Image.open(img["path"]).convert("RGB")
        if isinstance(img.get("image"), Image.Image):
            return img["image"].convert("RGB")
    raise TypeError(f"Unsupported image: {type(img)!r}")


@torch.no_grad()
def encode_images(model, pp, records, batch=128):
    mu, nrm, buf = [], [], []

    def flush():
        if not buf:
            return
        z = model.encode_image(torch.stack(buf).to(DEVICE), normalize=False).float()
        mu.append(F.normalize(z, dim=-1).cpu())
        nrm.append(z.norm(dim=-1).cpu())
        buf.clear()

    for r in records:
        buf.append(pp(_to_pil(r)))
        if len(buf) >= batch:
            flush()
    flush()
    return torch.cat(mu), torch.cat(nrm)


@torch.no_grad()
def encode_texts(model, tok, caps, batch=256):
    mu, nrm = [], []
    for i in range(0, len(caps), batch):
        z = model.encode_text(tok(caps[i:i + batch]).to(DEVICE), normalize=False).float()
        mu.append(F.normalize(z, dim=-1).cpu())
        nrm.append(z.norm(dim=-1).cpu())
    return torch.cat(mu), torch.cat(nrm)


def norm_to_kappa(norm, beta):
    c = (norm / (norm + beta)).clamp(0.0, 1.0 - EPS)
    k = c * (DIM - c ** 2) / (1.0 - c ** 2)
    return k.clamp(max=KAPPA_MAX)


@torch.no_grad()
def cosine_stats(image_mu, text_mu, threshold, ki, kt, chunk=512):
    """Global min cosine, count at/below the global surrogate threshold, and
    exact per-pair violations of cos >= -kappa_c/kappa_q per query direction."""
    gmin = math.inf
    n_below = 0
    viol_i2t = viol_t2i = 0
    margin_i2t = margin_t2i = math.inf
    total = image_mu.size(0) * text_mu.size(0)
    for s in range(0, image_mu.size(0), chunk):
        block = image_mu[s:s + chunk] @ text_mu.T
        gmin = min(gmin, float(block.min()))
        n_below += int((block <= threshold).sum())
        thr_i2t = -(kt[None, :] / ki[s:s + chunk, None])  # query = image
        thr_t2i = -(ki[s:s + chunk, None] / kt[None, :])  # query = text
        viol_i2t += int((block < thr_i2t).sum())
        viol_t2i += int((block < thr_t2i).sum())
        margin_i2t = min(margin_i2t, float((block - thr_i2t).min()))
        margin_t2i = min(margin_t2i, float((block - thr_t2i).min()))
    return {
        "min_cosine": gmin, "n_pairs_total": total,
        "n_at_or_below_surrogate": n_below,
        "n_violations_i2t": viol_i2t, "n_violations_t2i": viol_t2i,
        "min_margin_i2t": margin_i2t, "min_margin_t2i": margin_t2i,
    }


def main():
    result = {"kappa_max_clamp": KAPPA_MAX, "eps": EPS, "dim": DIM, "c0": C0, "seeds": {}}

    for seed in (0, 1, 2):
        ckpt = Path(SEED_CKPT.format(seed=seed))
        print(f"\n===== seed {seed} : {ckpt} =====", flush=True)
        model, pp, tok = load_model(ckpt)
        img_ref, txt_ref = cc3m_mean_norms(model, pp, tok)
        ratio = (1.0 - C0) / C0
        bi_cc3m, bt_cc3m = img_ref * ratio, txt_ref * ratio
        print(f"  CC3M refs: img={img_ref:.4f} txt={txt_ref:.4f}"
              f" -> beta img={bi_cc3m:.4f} txt={bt_cc3m:.4f}", flush=True)
        seed_out = {"cc3m_ref_norm_image": img_ref, "cc3m_ref_norm_text": txt_ref,
                    "beta_image": bi_cc3m, "beta_text": bt_cc3m, "datasets": {}}

        for data_arg, label in DATASETS:
            split = default_split_for_data(data_arg)
            records = base.load_records(data_arg, split)
            caps, i2t, t2i = base.build_ground_truth(records)
            print(f"  {label}: {len(records)} imgs, {len(caps)} caps", flush=True)

            img_mu, img_norm = encode_images(model, pp, records)
            txt_mu, txt_norm = encode_texts(model, tok, caps)

            # eval-mean beta = per-evaluation-set robustness variant
            bi_eval = float(img_norm.mean()) * ratio
            bt_eval = float(txt_norm.mean()) * ratio

            def kappa_block(beta_i, beta_t):
                ki = norm_to_kappa(img_norm, beta_i)
                kt = norm_to_kappa(txt_norm, beta_t)
                kmin = float(min(ki.min(), kt.min()))
                kmax = float(max(ki.max(), kt.max()))
                thr = -0.5 * kmin / kmax
                st = cosine_stats(img_mu, txt_mu, thr, ki, kt)
                total = st["n_pairs_total"]
                return {
                    "beta_image": beta_i, "beta_text": beta_t,
                    "kappa_image_min": float(ki.min()), "kappa_image_max": float(ki.max()),
                    "kappa_text_min": float(kt.min()), "kappa_text_max": float(kt.max()),
                    "kappa_pooled_min": kmin, "kappa_pooled_max": kmax,
                    "threshold_neg_half_kmin_over_kmax": thr,
                    "min_cosine": st["min_cosine"],
                    "n_pairs_total": total,
                    "n_pairs_at_or_below_threshold": st["n_at_or_below_surrogate"],
                    "frac_at_or_below_threshold": st["n_at_or_below_surrogate"] / total,
                    "n_perpair_violations_i2t": st["n_violations_i2t"],
                    "n_perpair_violations_t2i": st["n_violations_t2i"],
                    "frac_perpair_violations_i2t": st["n_violations_i2t"] / total,
                    "frac_perpair_violations_t2i": st["n_violations_t2i"] / total,
                    "min_margin_i2t": st["min_margin_i2t"],
                    "min_margin_t2i": st["min_margin_t2i"],
                    "condition_all_pairs_satisfied": bool(
                        st["n_violations_i2t"] == 0 and st["n_violations_t2i"] == 0),
                }

            cc3m = kappa_block(bi_cc3m, bt_cc3m)
            evalm = kappa_block(bi_eval, bt_eval)

            d = {
                "n_images": len(records), "n_texts": len(caps),
                "min_cosine": cc3m["min_cosine"],  # beta-independent
                "img_norm_mean": float(img_norm.mean()), "txt_norm_mean": float(txt_norm.mean()),
                "img_norm_min": float(img_norm.min()), "img_norm_max": float(img_norm.max()),
                "txt_norm_min": float(txt_norm.min()), "txt_norm_max": float(txt_norm.max()),
                "beta_cc3m": cc3m,
                "beta_evalmean_table1": evalm,
            }
            seed_out["datasets"][label] = d
            for tag, b in (("cc3m-beta", cc3m), ("eval-beta", evalm)):
                print(f"      [{tag}] beta_img={b['beta_image']:.4f} beta_txt={b['beta_text']:.4f}"
                      f" kappa_img[{b['kappa_image_min']:.2f},{b['kappa_image_max']:.2f}]"
                      f" kappa_txt[{b['kappa_text_min']:.2f},{b['kappa_text_max']:.2f}]"
                      f" min_cos={b['min_cosine']:.4f} surrogate_thr={b['threshold_neg_half_kmin_over_kmax']:.4f}"
                      f" below_surrogate={100*b['frac_at_or_below_threshold']:.3f}%"
                      f" perpair_viol I2T={b['n_perpair_violations_i2t']}"
                      f" ({100*b['frac_perpair_violations_i2t']:.4f}%)"
                      f" T2I={b['n_perpair_violations_t2i']}"
                      f" ({100*b['frac_perpair_violations_t2i']:.4f}%)"
                      f" min_margin I2T={b['min_margin_i2t']:.4f} T2I={b['min_margin_t2i']:.4f}", flush=True)

        result["seeds"][str(seed)] = seed_out
        del model
        torch.cuda.empty_cache()

    (OUT / "cos_kappa_extremes.json").write_text(json.dumps(result, indent=2))
    print(f"\nwrote {OUT/'cos_kappa_extremes.json'}")

    # ---- pooled-across-all summary ----
    def pooled(variant):
        cos, kmin, kmax = [], [], []
        vi = vt = tot = 0
        margins = []
        for s in result["seeds"].values():
            for d in s["datasets"].values():
                b = d[variant]
                cos.append(b["min_cosine"])
                kmin.append(min(b["kappa_image_min"], b["kappa_text_min"]))
                kmax.append(max(b["kappa_image_max"], b["kappa_text_max"]))
                vi += b["n_perpair_violations_i2t"]
                vt += b["n_perpair_violations_t2i"]
                tot += b["n_pairs_total"]
                margins.append(min(b["min_margin_i2t"], b["min_margin_t2i"]))
        return min(cos), min(kmin), max(kmax), vi, vt, tot, min(margins)

    for variant, name in (("beta_cc3m", "held-out CC3M beta (paper)"),
                          ("beta_evalmean_table1", "eval-mean beta (robustness)")):
        gcos, gkmin, gkmax, vi, vt, tot, gmargin = pooled(variant)
        print(f"\n==== POOLED over all seeds x datasets [{name}] ====")
        print(f"  global min cosine        = {gcos:.4f}")
        print(f"  global kappa min (pooled)= {gkmin:.3f}")
        print(f"  global kappa max (pooled)= {gkmax:.3f}")
        print(f"  exact per-pair violations of cos >= -kappa_c/kappa_q:"
              f" I2T {vi}/{tot} ({100*vi/tot:.5f}%), T2I {vt}/{tot} ({100*vt/tot:.5f}%)")
        print(f"  worst per-pair margin min(cos + kappa_c/kappa_q) = {gmargin:.4f}")


if __name__ == "__main__":
    main()
