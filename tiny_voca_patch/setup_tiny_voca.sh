#!/usr/bin/env bash
# Clone tiny-voca at the commit the Gujarati patch was written against, apply
# the patch, and install it (with the prepare + annotate extras) into the
# current Python environment.
#
#   bash tiny_voca_patch/setup_tiny_voca.sh [target-dir]
set -euo pipefail

COMMIT=ca93ad1e35a834a9247347c6821cfeb4c82c6a96
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$HERE/../third_party/tiny-voca}"

if [ ! -d "$TARGET/.git" ]; then
  git clone --quiet https://github.com/n4ze3m/tiny-voca "$TARGET"
fi
cd "$TARGET"
git checkout --quiet "$COMMIT"
if git apply --check "$HERE/gujarati.patch" 2>/dev/null; then
  git apply "$HERE/gujarati.patch"
  echo "patched tiny-voca at $TARGET"
elif git apply --reverse --check "$HERE/gujarati.patch" 2>/dev/null; then
  echo "tiny-voca at $TARGET is already patched"
else
  echo "the patch does not apply to $TARGET; delete it and run again" >&2
  exit 1
fi
${PIP_INSTALL:-python -m pip install} --quiet -e ".[prepare,annotate]"
