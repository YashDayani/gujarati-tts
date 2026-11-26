#!/usr/bin/env bash
# Mac / Linux:  bash demo/start.sh   (needs Python 3.10+; the first run installs for a few minutes)
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First run: installing (a few minutes, needs internet)..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt
fi
( sleep 4; open http://localhost:8765 2>/dev/null || xdg-open http://localhost:8765 2>/dev/null || true ) &
.venv/bin/python app.py
