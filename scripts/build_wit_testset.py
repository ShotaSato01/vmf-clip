"""Build the WIT-EN retrieval test pool from the official WIT v1 test TSVs.

Pipeline:
  1. Parse the 5 official test shards; keep English rows with a non-empty
     ``caption_reference_description`` and jpeg/png mime type.
  2. Group rows by ``image_url`` so one image carries all of its unique
     reference descriptions (multi-positive ground truth).
  3. Order images deterministically by MD5(image_url) and download 500px-wide
     Wikimedia thumbnails (falling back to the original upload) until
     ``--download-target`` images succeed; every saved image is capped at a
     longest side of 512px.
  4. Deduplicate: exact byte duplicates and dHash near-duplicates inside the
     pool are merged (captions unioned); any image whose dHash matches COCO
     val2017 or the Flickr30k test split is dropped.
  5. Keep the first ``--pool-size`` survivors, write resized JPEGs to
     ``<out>/test/``, COCO-style captions to
     ``<out>/annotations/captions_test.json``, and the full provenance list
     (image_url/page_url/captions) to ``<out>/pool_metadata.tsv``.

The metadata TSV is the reproducibility artifact to publish alongside the
paper: re-running this script with the same TSVs reproduces the same pool up
to URL rot, and the TSV records exactly which images were used.
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import hashlib
import io
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

csv.field_size_limit(sys.maxsize)

# Wikimedia's User-Agent policy asks for a contact address
# (https://meta.wikimedia.org/wiki/User-Agent_policy). It is read from the
# environment so that no contact information is hard-coded in this release,
# e.g.: WIT_USER_AGENT="my-project/1.0 (me@example.org) urllib"
USER_AGENT = os.environ.get("WIT_USER_AGENT")
# Wikimedia only renders a fixed set of thumbnail widths for anonymous
# clients (HTTP 400 otherwise); 500 is the closest allowed bucket to 512.
THUMB_WIDTH = 500
SAVE_MAX_SIDE = 512


def parse_rows(raw_dir: Path) -> dict[str, dict]:
    by_url: dict[str, dict] = {}
    for shard in sorted(glob.glob(str(raw_dir / "wit_v1.test.all-*.tsv.gz"))):
        with gzip.open(shard, "rt", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row["language"] != "en":
                    continue
                caption = (row["caption_reference_description"] or "").strip()
                if not caption:
                    continue
                if row["mime_type"] not in ("image/jpeg", "image/png"):
                    continue
                url = row["image_url"]
                entry = by_url.setdefault(url, {"image_url": url, "page_urls": [], "captions": []})
                if caption not in entry["captions"]:
                    entry["captions"].append(caption)
                if row["page_url"] not in entry["page_urls"]:
                    entry["page_urls"].append(row["page_url"])
    return by_url


def thumb_url(image_url: str, width: int = THUMB_WIDTH) -> str | None:
    parsed = urllib.parse.urlparse(image_url)
    parts = parsed.path.split("/")
    # expected: ['', 'wikipedia', '<project>', '<a>', '<ab>', '<Filename>']
    if len(parts) != 6 or parts[1] != "wikipedia" or parts[3] == "thumb":
        return None
    project, h1, h2, filename = parts[2], parts[3], parts[4], parts[5]
    # path segments in the TSV are already percent-encoded; do not re-quote
    new_path = f"/wikipedia/{project}/thumb/{h1}/{h2}/{filename}/{width}px-{filename}"
    return urllib.parse.urlunparse(parsed._replace(scheme="https", path=new_path))


def fetch(url: str, timeout: float = 30.0, max_retries: int = 5) -> bytes | None:
    """GET with 429-aware exponential backoff (Wikimedia rate-limits datacenter IPs)."""
    import time

    delay = 30.0
    for _ in range(max_retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                return None
            retry_after = exc.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else delay
            time.sleep(min(wait, 300.0))
            delay = min(delay * 2, 300.0)
        except Exception:
            return None
    return None


def download_one(entry: dict, cache_dir: Path | None = None) -> dict | None:
    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / (hashlib.md5(entry["image_url"].encode()).hexdigest() + ".jpg")
        if cache_path.exists():
            try:
                image = Image.open(cache_path)
                image.load()
                return {**entry, "image": image.convert("RGB")}
            except Exception:
                cache_path.unlink(missing_ok=True)
    data = None
    thumb = thumb_url(entry["image_url"])
    if thumb:
        data = fetch(thumb)
    if data is None:
        data = fetch(entry["image_url"], timeout=90.0)
    if data is None:
        return None
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        image = image.convert("RGB")
    except Exception:
        return None
    if min(image.size) < 64:
        return None
    if max(image.size) > SAVE_MAX_SIDE:
        scale = SAVE_MAX_SIDE / max(image.size)
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)
    if cache_path is not None:
        image.save(cache_path, format="JPEG", quality=90)
    return {**entry, "image": image}


def dhash(image: Image.Image, hash_size: int = 8) -> int:
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    for row in range(hash_size):
        for col in range(hash_size):
            left = pixels[row * (hash_size + 1) + col]
            right = pixels[row * (hash_size + 1) + col + 1]
            value = (value << 1) | (left > right)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def load_reference_hashes(coco_val: Path, flickr_arrow_root: Path) -> list[int]:
    hashes: list[int] = []
    for path in sorted(coco_val.glob("*.jpg")):
        try:
            with Image.open(path) as img:
                hashes.append(dhash(img))
        except Exception:
            continue
    print(f"hashed {len(hashes)} COCO val2017 images", flush=True)
    try:
        from datasets import Dataset, concatenate_datasets

        arrow_files = sorted(flickr_arrow_root.rglob("*.arrow"))
        dataset = concatenate_datasets([Dataset.from_file(str(f)) for f in arrow_files])
        if "split" in dataset.column_names:
            dataset = dataset.filter(lambda ex: str(ex["split"]).lower() == "test")
        count = 0
        for example in dataset:
            image = example.get("image")
            if image is not None:
                hashes.append(dhash(image.convert("RGB")))
                count += 1
        print(f"hashed {count} Flickr30k test images", flush=True)
    except Exception as exc:
        print(f"WARNING: could not hash Flickr30k images ({exc}); cross-check limited to COCO", flush=True)
    return hashes


def main() -> None:
    data_root = Path(os.environ.get("VMF_CLIP_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=data_root / "wit" / "raw")
    parser.add_argument("--out-dir", type=Path, default=data_root / "wit")
    parser.add_argument("--coco-val", type=Path, default=data_root / "coco" / "val2017")
    parser.add_argument("--flickr-root", type=Path, default=data_root / "nlphuji___flickr30k")
    parser.add_argument("--pool-size", type=int, default=5000)
    parser.add_argument("--download-target", type=int, default=5600)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.4, help="seconds between requests (rate-limit politeness)")
    parser.add_argument("--near-dup-hamming", type=int, default=4)
    args = parser.parse_args()

    if not USER_AGENT:
        raise RuntimeError(
            "Set WIT_USER_AGENT to a Wikimedia-compliant user agent with contact information, "
            'e.g. WIT_USER_AGENT="my-project/1.0 (me@example.org) urllib" '
            "(https://meta.wikimedia.org/wiki/User-Agent_policy)."
        )

    by_url = parse_rows(args.raw_dir)
    print(f"unique candidate images (EN, ref-desc, jpeg/png): {len(by_url)}", flush=True)
    ordered = sorted(by_url.values(), key=lambda e: hashlib.md5(e["image_url"].encode()).hexdigest())

    reference_hashes = load_reference_hashes(args.coco_val, args.flickr_root)

    import time

    cache_dir = args.out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[dict] = []
    failures = 0
    cursor = 0
    while len(downloaded) < args.download_target and cursor < len(ordered):
        entry = ordered[cursor]
        cursor += 1
        was_cached = (cache_dir / (hashlib.md5(entry["image_url"].encode()).hexdigest() + ".jpg")).exists()
        result = download_one(entry, cache_dir)
        if result is None:
            failures += 1
        else:
            downloaded.append(result)
        if not was_cached:
            time.sleep(args.delay)
        if cursor % 200 == 0:
            print(f"downloaded {len(downloaded)} (failures {failures}, tried {cursor})", flush=True)
    print(f"download done: {len(downloaded)} ok, {failures} failed, {cursor} attempted", flush=True)

    kept: list[dict] = []
    kept_hashes: list[int] = []
    seen_md5: set[str] = set()
    stats = {"exact_dup": 0, "near_dup_internal": 0, "near_dup_reference": 0}
    for entry in downloaded:
        buffer = io.BytesIO()
        entry["image"].save(buffer, format="JPEG", quality=90)
        entry["jpeg_bytes"] = buffer.getvalue()
        digest = hashlib.md5(entry["jpeg_bytes"]).hexdigest()
        if digest in seen_md5:
            stats["exact_dup"] += 1
            continue
        entry_hash = dhash(entry["image"])
        internal = next(
            (i for i, h in enumerate(kept_hashes) if hamming(h, entry_hash) <= args.near_dup_hamming), None
        )
        if internal is not None:
            stats["near_dup_internal"] += 1
            for caption in entry["captions"]:
                if caption not in kept[internal]["captions"]:
                    kept[internal]["captions"].append(caption)
            continue
        if any(hamming(h, entry_hash) <= args.near_dup_hamming for h in reference_hashes):
            stats["near_dup_reference"] += 1
            continue
        seen_md5.add(digest)
        kept_hashes.append(entry_hash)
        kept.append(entry)
    print(f"dedup stats: {stats}; survivors: {len(kept)}", flush=True)

    pool_entries = kept[: args.pool_size]
    if len(pool_entries) < args.pool_size:
        print(f"WARNING: only {len(pool_entries)} images available for pool of {args.pool_size}", flush=True)

    image_dir = args.out_dir / "test"
    annotation_dir = args.out_dir / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    images_json = []
    annotations_json = []
    annotation_id = 0
    with (args.out_dir / "pool_metadata.tsv").open("w", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["image_id", "file_name", "image_url", "page_urls", "num_captions", "captions_json"])
        for image_id, entry in enumerate(pool_entries, start=1):
            file_name = f"wit_{image_id:05d}.jpg"
            (image_dir / file_name).write_bytes(entry["jpeg_bytes"])
            images_json.append({"id": image_id, "file_name": file_name})
            for caption in entry["captions"]:
                annotation_id += 1
                annotations_json.append({"id": annotation_id, "image_id": image_id, "caption": caption})
            writer.writerow(
                [
                    image_id,
                    file_name,
                    entry["image_url"],
                    " ".join(entry["page_urls"]),
                    len(entry["captions"]),
                    json.dumps(entry["captions"], ensure_ascii=False),
                ]
            )

    with (annotation_dir / "captions_test.json").open("w") as fh:
        json.dump({"images": images_json, "annotations": annotations_json}, fh, ensure_ascii=False)

    caption_counts = [len(e["captions"]) for e in pool_entries]
    print(
        json.dumps(
            {
                "pool_images": len(pool_entries),
                "total_captions": sum(caption_counts),
                "multi_positive_images": sum(1 for c in caption_counts if c > 1),
                "max_captions_per_image": max(caption_counts) if caption_counts else 0,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
