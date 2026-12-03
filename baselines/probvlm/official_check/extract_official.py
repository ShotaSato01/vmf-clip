#!/usr/bin/env python3
"""Build probvlm_official.py: verbatim extracts of the official ProbVLM code.

The official modules (src/utils.py, src/train_probVLM.py) import `clip`, `ds`, LAVIS, ... at module level,
so the few classes/functions the degeneration check needs are copied out unchanged (source segments taken
with `ast`, nothing edited) from a checkout of github.com/ExplainableML/ProbVLM (MIT license) at commit
cb69f28b1ab23142a1c671e004b09b5cb5d8a204.

Usage: python extract_official.py /path/to/ProbVLM   -> ./probvlm_official.py
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

COMMIT = "cb69f28b1ab23142a1c671e004b09b5cb5d8a204"
EXTRACTS = [
    ("src/networks.py", "BayesCap_MLP"),
    ("src/networks.py", "BayesCap_for_CLIP"),
    ("src/losses.py", "GenGaussLoss"),
    ("src/losses.py", "TempCombLoss"),
    ("src/train_probVLM.py", "train_ProbVLM"),
    ("src/utils.py", "get_GGuncer"),
    ("src/utils.py", "multi_fwpass_ProbVLM"),
    ("src/train_probVLM.py", "eval_ProbVLM"),
    ("src/utils.py", "emb_mae"),
    ("src/utils.py", "emb_mse"),
]
HEADER = '''"""Verbatim extracts from github.com/ExplainableML/ProbVLM (commit in COMMIT).
Only the listed classes/functions are copied, unchanged, to avoid importing clip/LAVIS deps."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm
'''


def segment(path: Path, name: str) -> str:
    text = path.read_text()
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.get_source_segment(text, node, padded=True)
    raise KeyError(f"{name} not found in {path}")


def main():
    src = Path(sys.argv[1])
    head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        print(f"warning: {src} is at {head or 'unknown'}, expected {COMMIT}", file=sys.stderr)
    parts = [HEADER]
    for rel, name in EXTRACTS:
        parts.append(f"\n# ---- from {rel}: {name}\n{segment(src / rel, name)}\n")
    here = Path(__file__).resolve().parent
    (here / "probvlm_official.py").write_text("".join(parts))
    (here / "COMMIT").write_text(COMMIT + "\n")
    print(f"wrote {here / 'probvlm_official.py'}")


if __name__ == "__main__":
    main()
