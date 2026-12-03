#!/usr/bin/env python3
"""Reproduce Figure 2 of the main paper.

Selection is deterministic and identical to the paper: among COCO image-to-text
queries whose ground-truth captions all fall outside the top 10 (Failure@10)
under the OpenCLIP baseline's cosine retrieval, take the single lowest-norm and
the single highest-norm query image (ties broken toward the worse ground-truth
rank), and render each as one panel: the query image, its ground-truth caption,
and the top-3 retrieved captions with source-image thumbnails.

Produces:
  - coco_openclip_norm_failure_high_low.png   (the paper's Figure 2)
  - coco_openclip_norm_failure_high_low.json  (selection metadata)
"""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
OPENCLIP_SRC = REPO_ROOT / "vMF_CLIP" / "src"
# The paper's Figure 2 (and Appendix A) use the shared OpenCLIP baseline
# checkpoint, not the per-seed Table-1 baselines.
OPENCLIP_CKPT = Path(os.environ.get(
    "VMF_CLIP_OPENCLIP_CKPT",
    REPO_ROOT / "logs" / "Open_CLIP_shared_baseline" / "checkpoints" / "epoch_30.pt"))
COCO_DIR = Path(os.environ.get("VMF_CLIP_DATA_ROOT", REPO_ROOT / "data")) / "coco"
OUT_DIR = REPO_ROOT / "outputs" / "figure2"

TOP_K = 10          # Failure@K threshold
SHOW_TOP = 3        # retrieved captions rendered per panel
TAIL_FRACTION = 0.20
PANEL_W = 920
PANEL_H = 390
BATCH = 128


# ---------------------------------------------------------------------------
# model / data loading
# ---------------------------------------------------------------------------

def purge_open_clip():
    for name in list(sys.modules):
        if name.split(".")[0] in ("open_clip", "vmf_clip"):
            del sys.modules[name]


def import_open_clip(src: Path):
    purge_open_clip()
    s = str(src)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)
    return importlib.import_module("vmf_clip")


def load_checkpoint(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt


def load_model(src: Path, ckpt: Path, device: torch.device):
    oc = import_open_clip(src)
    sd = load_checkpoint(ckpt)
    model, _, preprocess = oc.create_model_and_transforms(
        "ViT-B-32", pretrained=None, load_weights=False, output_dict=True
    )
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return model, oc.get_tokenizer("ViT-B-32"), preprocess


def load_coco():
    ann = json.loads((COCO_DIR / "annotations" / "captions_val2017.json").read_text())
    img_map = {d["id"]: d["file_name"] for d in ann["images"]}
    cap_map: dict[int, list[str]] = {}
    for a in ann["annotations"]:
        cap_map.setdefault(a["image_id"], []).append(a["caption"])
    records = []
    for image_id, fname in img_map.items():
        records.append({
            "image_id": image_id,
            "path": str(COCO_DIR / "val2017" / fname),
            "captions": cap_map.get(image_id, []),
        })
    return records


class ImgDs(Dataset):
    def __init__(self, paths, pre): self.paths, self.pre = paths, pre
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return self.pre(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def encode_images(model, paths, preprocess, bs, device):
    ds = ImgDs(paths, preprocess)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    norms, mus = [], []
    for batch in tqdm(dl, desc="  img"):
        raw = model.encode_image(batch.to(device), normalize=False).float()
        norms.append(raw.norm(dim=-1).cpu())
        mus.append(F.normalize(raw, dim=-1).cpu())
    return torch.cat(mus), torch.cat(norms)


@torch.no_grad()
def encode_texts(model, tokenizer, captions, bs, device):
    norms, mus = [], []
    for i in tqdm(range(0, len(captions), bs), desc="  txt"):
        tokens = tokenizer(captions[i:i+bs]).to(device)
        raw = model.encode_text(tokens, normalize=False).float()
        norms.append(raw.norm(dim=-1).cpu())
        mus.append(F.normalize(raw, dim=-1).cpu())
    return torch.cat(mus), torch.cat(norms)


# ---------------------------------------------------------------------------
# ground truth, ranks, and retrieval
# ---------------------------------------------------------------------------

def build_ground_truth(records):
    """Flatten captions; map each image to its caption indices and back."""
    captions: list[str] = []
    image_to_text: list[list[int]] = []
    caption_to_image: list[int] = []
    for img_idx, rec in enumerate(records):
        idxs = []
        for cap in rec["captions"]:
            idxs.append(len(captions))
            captions.append(cap)
            caption_to_image.append(img_idx)
        image_to_text.append(idxs)
    return captions, image_to_text, caption_to_image


def compute_i2t_best_ranks(img_mu, txt_mu, image_to_text, chunk=512):
    """1-indexed rank of the best-scoring ground-truth caption per image query."""
    n_img = img_mu.shape[0]
    ranks = torch.zeros(n_img, dtype=torch.long)
    for s in range(0, n_img, chunk):
        scores = img_mu[s:s+chunk] @ txt_mu.T
        for r in range(scores.shape[0]):
            gt = image_to_text[s + r]
            best_gt = scores[r, gt].max()
            ranks[s + r] = 1 + int((scores[r] > best_gt).sum())
    return ranks


def compute_top_retrievals(query_index, img_mu, txt_mu, captions,
                           image_to_text, caption_to_image, records, top_n):
    scores = img_mu[query_index] @ txt_mu.T
    order = torch.argsort(scores, descending=True)
    gt_set = set(image_to_text[query_index])
    retrieved = []
    for rank, cap_idx in enumerate(order[:top_n].tolist(), start=1):
        src_img = caption_to_image[cap_idx]
        is_correct = cap_idx in gt_set
        retrieved.append(RetrievedCaption(
            rank=rank,
            caption_index=cap_idx,
            image_index=src_img,
            image_id=int(records[src_img]["image_id"]),
            caption=captions[cap_idx],
            is_correct=is_correct,
            image_path=records[src_img]["path"],
            note="ground-truth caption" if is_correct else "retrieved negative",
        ))
    return retrieved


# ---------------------------------------------------------------------------
# panel selection (identical to the paper)
# ---------------------------------------------------------------------------

def top_bottom_masks(norms: torch.Tensor, fraction: float):
    count = max(1, int(round(norms.numel() * fraction)))
    order = torch.argsort(norms)
    low_mask = torch.zeros(norms.numel(), dtype=torch.bool)
    high_mask = torch.zeros(norms.numel(), dtype=torch.bool)
    low_mask[order[:count]] = True
    high_mask[order[-count:]] = True
    return low_mask, high_mask


def value_percentiles(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values)
    pct = torch.empty(values.numel(), dtype=torch.float32)
    if values.numel() <= 1:
        pct.fill_(100.0)
        return pct
    pct[order] = torch.linspace(0.0, 100.0, values.numel())
    return pct


def select_failure_queries(norms: torch.Tensor, ranks: torch.Tensor,
                           top_k: int, tail_fraction: float):
    """Lowest-/highest-norm Failure@K queries, ties broken toward worse rank."""
    failure = ranks > top_k
    low_mask, high_mask = top_bottom_masks(norms, tail_fraction)
    all_idx = torch.arange(norms.numel())

    def pick(layers, key):
        for layer in layers:
            idxs = torch.nonzero(layer, as_tuple=False).view(-1).tolist()
            if idxs:
                idxs.sort(key=key)
                return idxs[0]
        raise RuntimeError("No candidate query found.")

    low = pick(
        [low_mask & failure, failure, torch.ones_like(failure)],
        key=lambda i: (float(norms[i]), -int(ranks[i])),
    )
    high = pick(
        [high_mask & failure, failure, torch.ones_like(failure)],
        key=lambda i: (-float(norms[i]), -int(ranks[i])),
    )
    del all_idx
    return low, high


# ---------------------------------------------------------------------------
# rendering (identical layout to the paper figure)
# ---------------------------------------------------------------------------

@dataclass
class RetrievedCaption:
    rank: int
    caption_index: int
    image_index: int
    image_id: int
    caption: str
    is_correct: bool
    image_path: str
    note: str


@dataclass
class PanelExample:
    quadrant: str
    title: str
    query_index: int
    image_id: int
    image_path: str
    norm: float
    norm_percentile: float
    rank: int
    success_at_k: bool
    gt_captions: list[str]
    retrieved: list[RetrievedCaption]


def ensure_pil_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates.extend(["DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"])
    else:
        candidates.extend(["DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def font_size(font, default: int = 16) -> int:
    return int(getattr(font, "size", default))


def fit_center_crop(image: Image.Image, size) -> Image.Image:
    return ImageOps.fit(image.convert("RGB"), size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def wrap_text_to_pixel_width(draw, text, font, max_width) -> list[str]:
    text = " ".join(str(text).split())
    if not text:
        return [""]
    words = text.split(" ")
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def text_block_height(num_lines: int, font, line_spacing: int = 3) -> int:
    if num_lines <= 0:
        return 0
    return num_lines * font_size(font) + max(0, num_lines - 1) * line_spacing


def draw_text_block(draw, xy, text, font, fill, max_width, line_spacing: int = 3):
    lines = wrap_text_to_pixel_width(draw, text, font, max_width)
    x, y = xy
    step = font_size(font) + line_spacing
    for line in lines:
        draw.text((x, y), line, font=font, fill=fill)
        y += step
    return y, lines


def primary_gt_caption(example: PanelExample) -> str:
    for caption in example.gt_captions:
        cleaned = " ".join(str(caption).split())
        if cleaned:
            return cleaned
    return ""


def compute_gt_block_height(draw, example, max_width, label_font, body_font, line_spacing: int = 2) -> int:
    gt_text = primary_gt_caption(example)
    if not gt_text:
        return 0
    gt_lines = wrap_text_to_pixel_width(draw, gt_text, body_font, max_width)
    return font_size(label_font) + 6 + text_block_height(len(gt_lines), body_font, line_spacing)


def compute_card_layouts(draw, retrieved, panel_w) -> list[dict[str, Any]]:
    body_font = load_font(31)
    card_w = panel_w - 340
    text_x_offset = 136
    right_padding = 22
    max_text_width = card_w - text_x_offset - right_padding
    thumb_h = 62
    min_card_h = 88
    line_spacing = 2
    layouts: list[dict[str, Any]] = []
    for item in retrieved:
        lines = wrap_text_to_pixel_width(draw, item.caption, body_font, max_text_width)
        caption_h = text_block_height(len(lines), body_font, line_spacing)
        content_h = max(thumb_h, caption_h)
        card_h = max(min_card_h, content_h + 24)
        layouts.append({
            "lines": lines,
            "card_h": int(card_h),
            "mark": "OK" if item.is_correct else "X",
            "max_text_width": int(max_text_width),
            "line_spacing": int(line_spacing),
        })
    return layouts


def required_panel_height(example: PanelExample, panel_width: int, min_panel_height: int) -> int:
    dummy = Image.new("RGB", (16, 16), "white")
    draw = ImageDraw.Draw(dummy)
    layouts = compute_card_layouts(draw, example.retrieved, panel_width)
    card_y = 76
    card_gap = 9
    for layout in layouts:
        card_y += layout["card_h"] + card_gap
    cards_bottom = card_y - card_gap
    gt_label_font = load_font(27, bold=True)
    gt_body_font = load_font(24)
    gt_block_h = compute_gt_block_height(draw, example, 226, gt_label_font, gt_body_font)
    gt_bottom = 318 + 12 + gt_block_h + 16
    return int(max(min_panel_height, cards_bottom + 16, gt_bottom))


def draw_panel(canvas, example, origin, panel_size, top_k):
    panel_x, panel_y = origin
    panel_w, panel_h = panel_size
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        [panel_x, panel_y, panel_x + panel_w, panel_y + panel_h],
        radius=18, fill="white", outline="#1f1f1f", width=2,
    )

    title_font = load_font(34, bold=True)
    section_font = load_font(28)
    body_font = load_font(31)
    body_bold = load_font(28, bold=True)
    mark_font = load_font(34, bold=True)
    gt_label_font = load_font(27, bold=True)
    gt_body_font = load_font(24)

    draw.text((panel_x + panel_w // 2, panel_y + 12), example.title,
              font=title_font, fill="#111111", anchor="ma")
    draw.text((panel_x + 140, panel_y + 54), "Query image",
              font=section_font, fill="#111111", anchor="ma")

    query_box = [panel_x + 24, panel_y + 92, panel_x + 250, panel_y + 318]
    draw.rounded_rectangle(query_box, radius=14, fill="#fbfbfc", outline="#3c3c3c", width=2)
    query_image = fit_center_crop(ensure_pil_rgb(example.image_path), (206, 206))
    canvas.paste(query_image, (query_box[0] + 10, query_box[1] + 10))

    gt_x = query_box[0]
    gt_y = query_box[3] + 12
    gt_max_width = query_box[2] - query_box[0]
    draw.text((gt_x, gt_y), "Ground Truth", font=gt_label_font, fill="#111111")
    draw_text_block(
        draw, (gt_x, gt_y + font_size(gt_label_font) + 6),
        primary_gt_caption(example), gt_body_font, "#111111",
        max_width=gt_max_width, line_spacing=2,
    )

    mark_col_center_x = panel_x + 296
    card_x = panel_x + 320
    card_y = panel_y + 76
    card_w = panel_w - 344
    card_gap = 9
    thumb_size = (82, 62)
    text_x = card_x + 136
    thumb_x_offset = 40
    thumb_y_offset = 12
    text_y_offset = 8

    layouts = compute_card_layouts(draw, example.retrieved, panel_w)

    for item, layout in zip(example.retrieved, layouts):
        card_h = layout["card_h"]
        draw.rounded_rectangle(
            [card_x, card_y, card_x + card_w, card_y + card_h],
            radius=12, fill="#ffffff", outline="#3c3c3c", width=2,
        )
        draw.text((card_x + 10, card_y + 8), str(item.rank), font=body_bold, fill="#111111")

        thumb_x = card_x + thumb_x_offset
        thumb_y = card_y + thumb_y_offset
        draw.rounded_rectangle(
            [thumb_x, thumb_y, thumb_x + thumb_size[0], thumb_y + thumb_size[1]],
            radius=6, fill="#f7f7f7", outline="#d0d0d0", width=1,
        )
        thumb = fit_center_crop(ensure_pil_rgb(item.image_path), thumb_size)
        canvas.paste(thumb, (thumb_x, thumb_y))

        draw_text_block(
            draw, (text_x, card_y + text_y_offset), item.caption, body_font, "#111111",
            max_width=layout["max_text_width"], line_spacing=layout["line_spacing"],
        )

        mark = layout["mark"]
        mark_color = "#2ca02c" if item.is_correct else "#d62728"
        mark_bbox = draw.textbbox((0, 0), mark, font=mark_font)
        mark_w = mark_bbox[2] - mark_bbox[0]
        mark_h = mark_bbox[3] - mark_bbox[1]
        draw.text((mark_col_center_x - mark_w / 2, card_y + card_h / 2 - mark_h / 2 - 2),
                  mark, font=mark_font, fill=mark_color)

        card_y += card_h + card_gap


def render_figure(examples, output_path: Path, top_k: int, panel_width: int, panel_height: int):
    margin = 14
    panel_gap = 12
    required_heights = [required_panel_height(ex, panel_width, panel_height) for ex in examples]
    row_height = max(required_heights)
    canvas_w = margin * 2 + panel_width * len(examples) + panel_gap * (len(examples) - 1)
    canvas_h = margin * 2 + row_height
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#f4f4f2")
    for idx, example in enumerate(examples):
        draw_panel(canvas, example, (margin + idx * (panel_width + panel_gap), margin),
                   (panel_width, row_height), top_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    print(f"Saved figure to {output_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_coco()
    captions, image_to_text, caption_to_image = build_ground_truth(records)
    print(f"{len(records)} images, {len(captions)} captions")

    print(f"loading OpenCLIP baseline: {OPENCLIP_CKPT}")
    model, tokenizer, preprocess = load_model(OPENCLIP_SRC, OPENCLIP_CKPT, device)
    img_mu, img_norm = encode_images(model, [r["path"] for r in records], preprocess, BATCH, device)
    txt_mu, _ = encode_texts(model, tokenizer, captions, BATCH, device)

    ranks = compute_i2t_best_ranks(img_mu, txt_mu, image_to_text)
    pct = value_percentiles(img_norm)
    low, high = select_failure_queries(img_norm, ranks, TOP_K, TAIL_FRACTION)

    examples = []
    for query_index, quadrant, title in [
        (low, "low_failure", f"Low norm / Failure@{TOP_K}"),
        (high, "high_failure", f"High norm / Failure@{TOP_K}"),
    ]:
        retrieved = compute_top_retrievals(
            query_index, img_mu, txt_mu, captions,
            image_to_text, caption_to_image, records, SHOW_TOP)
        examples.append(PanelExample(
            quadrant=quadrant,
            title=title,
            query_index=int(query_index),
            image_id=int(records[query_index]["image_id"]),
            image_path=records[query_index]["path"],
            norm=float(img_norm[query_index]),
            norm_percentile=float(pct[query_index]),
            rank=int(ranks[query_index]),
            success_at_k=bool(ranks[query_index] <= TOP_K),
            gt_captions=list(records[query_index]["captions"]),
            retrieved=retrieved,
        ))
        print(f"{quadrant}: query {int(query_index)} | norm {float(img_norm[query_index]):.2f} "
              f"(pct {float(pct[query_index]):.2f}) | best-GT rank {int(ranks[query_index])}")

    render_figure(examples, OUT_DIR / "coco_openclip_norm_failure_high_low.png",
                  TOP_K, PANEL_W, PANEL_H)

    metadata = {
        "checkpoint": str(OPENCLIP_CKPT),
        "score_type": "cosine",
        "num_images": len(records),
        "num_captions": len(captions),
        "top_k": TOP_K,
        "tail_fraction": TAIL_FRACTION,
        "show_top": SHOW_TOP,
        "norm_stats": {
            "min": float(img_norm.min()), "max": float(img_norm.max()),
            "mean": float(img_norm.mean()), "median": float(img_norm.median()),
        },
        "examples": [asdict(e) for e in examples],
    }
    (OUT_DIR / "coco_openclip_norm_failure_high_low.json").write_text(
        json.dumps(metadata, indent=1))
    print(f"Saved metadata to {OUT_DIR / 'coco_openclip_norm_failure_high_low.json'}")


if __name__ == "__main__":
    main()
