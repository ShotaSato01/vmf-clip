#!/bin/bash
# Copy the three PCME++ files that pcmepp_main.py imports VERBATIM from the official repository
# (github.com/naver-ai/pcmepp, MIT license, commit 8829c0d) into ./official/. Nothing is modified.
#
# Usage:  ./fetch_official.sh [path/to/existing/pcmepp/checkout]
#   without an argument the repository is cloned into ./official/_upstream (removed afterwards).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT=8829c0d75b734e36c193b998b5963c1187fa59b2
SRC="${1:-}"
if [ -z "$SRC" ]; then
  SRC="$HERE/official/_upstream"
  rm -rf "$SRC"
  git clone -q https://github.com/naver-ai/pcmepp.git "$SRC"
  CLEANUP=1
fi
git -C "$SRC" checkout -q "$COMMIT"
mkdir -p "$HERE/official"
cp "$SRC/pcmepp/modules/aggr/gpo.py"      "$HERE/official/gpo.py"
cp "$SRC/pcmepp/augmentation.py"          "$HERE/official/augmentation.py"
cp "$SRC/pcmepp/criterions/pcmepp.py"     "$HERE/official/pcmepp.py"
cp "$SRC/LICENSE" "$SRC/NOTICE"           "$HERE/official/"
: > "$HERE/official/__init__.py"
echo "$COMMIT" > "$HERE/official/COMMIT"
[ "${CLEANUP:-0}" = 1 ] && rm -rf "$SRC"
echo "copied gpo.py, augmentation.py, pcmepp.py (+ LICENSE, NOTICE) @ $COMMIT into $HERE/official/"
