#!/usr/bin/env bash
# Assemble the online demo into web/.deploy/ (a static page + one Python function), then deploy:
#   bash web/build.sh && vercel deploy web/.deploy --prod
# The folder is overwritten in place, so its Vercel project link (.vercel/) is kept.
set -euo pipefail
WEB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$WEB/.." && pwd)"
OUT="$WEB/.deploy"
mkdir -p "$OUT/api" "$OUT/lib/tiny_voca" "$OUT/model"
cp "$WEB/index.html" "$WEB/requirements.txt" "$WEB/vercel.json" "$OUT/"
cp "$WEB/api/speak.py" "$OUT/api/"
rsync -a --exclude __pycache__ --exclude audio.py "$REPO/src/gujarati_voca" "$OUT/lib/"
cp "$REPO/vendor/tiny_voca/text.py" "$REPO/vendor/tiny_voca/LICENSE" "$OUT/lib/tiny_voca/"
printf '"""Only the text front end of tiny-voca (Apache-2.0, github.com/n4ze3m/tiny-voca)."""\n' > "$OUT/lib/tiny_voca/__init__.py"
cp "$REPO/models/gujarati-voca.onnx" "$REPO/models/gujarati-voca.json" "$OUT/model/"
echo "built $OUT"
