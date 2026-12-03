# Datasets

Place the datasets here (or set `VMF_CLIP_DATA_ROOT` / `DATA_DIR` to another
location):

- `cc3m/` — Conceptual Captions 3M in WebDataset format:
  `cc3m-train-{0000..0575}.tar` (2,905,954 pairs) and
  `cc3m-validation-{0000..0015}.tar` (13,443 pairs). See
  https://github.com/rom1504/img2dataset for downloading CC3M into WebDataset
  shards.
- `coco/` — COCO val2017 images under `val2017/` and
  `annotations/captions_val2017.json`.
- `nlphuji___flickr30k` — HuggingFace `nlphuji/flickr30k` (arrow cache; the
  eval scripts create/read it via `datasets`). The `test` split is used.
- `wit/` — WIT-EN retrieval pool: `test/wit_*.jpg` images plus COCO-style
  `annotations/captions_test.json`. Built from the official WIT v1 test TSVs
  (English rows with a non-empty `caption_reference_description`): images are
  grouped by `image_url` (multiple reference descriptions become
  multi-positive captions), downloaded as 500px-wide Wikimedia thumbnails
  (original upload as fallback) and saved with the longest side capped at
  512px, exact
  and dHash near-duplicates are merged, images near-duplicating COCO val2017
  or the Flickr30k test split are dropped, and the first 5,000 survivors in
  MD5(image_url) order form the pool. `wit_pool_metadata.tsv` (shipped in
  this directory) records the image_url/page_url/captions of every pool image
  for reproducibility; the build script is `scripts/build_wit_testset.py`,
  which regenerates the pool from the official test TSVs (place them under
  `data/wit/raw/`) up to URL rot. The TSVs:

  ```bash
  mkdir -p wit/raw && cd wit/raw
  for i in 0 1 2 3 4; do
    curl -sO "https://storage.googleapis.com/gresearch/wit/wit_v1.test.all-0000${i}-of-00005.tsv.gz"
  done
  ```

## Licensing

The datasets above are not redistributed here; each is obtained from its
original source and remains subject to that source's own license and terms of
use (CC3M: Google's Conceptual Captions license; COCO: annotations CC BY 4.0,
images under Flickr terms; Flickr30k: the original Flickr30k terms, research
use).

One exception is redistributed here: `wit_pool_metadata.tsv` lists the image
URLs, page URLs and reference descriptions of the 5,000 WIT-EN pool images. It
is derived from the WIT dataset, which is available under the Creative Commons
Attribution-ShareAlike 3.0 Unported license (CC BY-SA 3.0,
https://github.com/google-research-datasets/wit); the caption text originates
from Wikipedia/Wikimedia contributors, individually attributable through the
`page_urls` column. This file is therefore redistributed under CC BY-SA 3.0 and
is *not* covered by the repository's MIT license. No WIT images are included;
they are downloaded from Wikimedia at build time and remain under their
individual licenses.
