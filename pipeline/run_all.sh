#!/usr/bin/env bash
# The whole Gujarati voice pipeline on one NVIDIA GPU machine (Linux or WSL2).
#
#   bash pipeline/run_all.sh            # set up (first time) and run every step
#   bash pipeline/run_all.sh status     # what is done, what is running
#
# Every step can be stopped (Ctrl-C, reboot, closed window) and resumed by
# running the same command again: finished work is kept and skipped.
#
# Settings (environment variables, all optional):
#   WORK=~/gujarati-voca-work   where audio, features, checkpoints go
#   HOURS=2.0                   hours of audio to generate in your voice
#   STEPS=25000                 fine-tuning steps
#   BATCH_FRAMES=9000           lower it (e.g. 6000) if training runs out of GPU memory
#   VOICE_REFS=voice/references.json   your reference clips (see docs/RECORD_YOUR_VOICE.md)
#   SPEAKER=YASH                name prefix of the three voices (SPEAKER_NEUTRAL, _HAPPY, _SERIOUS)
#   CARRY_AUDIO=<dir>           clips made earlier (generated.jsonl + <VOICE>/*.flac) to start from
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"           # the repository root
WORK="${WORK:-$HOME/gujarati-voca-work}"
HOURS="${HOURS:-2.0}"
STEPS="${STEPS:-25000}"
BATCH_FRAMES="${BATCH_FRAMES:-9000}"
SPEAKER="${SPEAKER:-YASH}"
REFS="$(cd "$(dirname "${VOICE_REFS:-$HERE/voice/references.json}")" && pwd)/$(basename "${VOICE_REFS:-references.json}")"
MAIN="${MAIN:-$HERE/.venv-main}"   # tiny-voca, word check, packaging, training
F5="${F5:-$HERE/.venv-f5}"         # IndicF5 (needs older numpy/transformers)
DEVICE="${DEVICE:-cuda}"
REDO_ROUNDS="${REDO_ROUNDS:-2}"
TORCH_INDEX=https://download.pytorch.org/whl/cu128                  # RTX 50xx (Blackwell) needs CUDA 12.8 builds
export TINY_VOCA_FRONTEND=gujarati MPLBACKEND=Agg USE_TF=0 USE_JAX=0
mkdir -p "$WORK/logs"
cd "$HERE"

say() { printf '\n\033[1m== %s\033[0m  (%s)\n' "$*" "$(date '+%H:%M')"; }
done_mark() { touch "$WORK/.done-$1"; }
is_done() { [ -f "$WORK/.done-$1" ]; }

if [ "${1:-}" = "status" ]; then
  for s in setup generate check package prepare annotate finetune samples; do
    printf '%-10s %s\n' "$s" "$(is_done $s && echo done || echo -)"
  done
  A="$WORK/audio-$(echo "$SPEAKER" | tr '[:upper:]' '[:lower:]')"
  [ -f "$A/generated.jsonl" ] && echo "clips generated: $(wc -l < "$A/generated.jsonl")"
  ls -t "$WORK"/logs/*.log 2>/dev/null | head -1 | xargs -r tail -n 3
  exit 0
fi

# ---------------------------------------------------------------- setup
# The Python environments live next to the code; a new Colab session starts without them.
if ! is_done setup || [ ! -x "$MAIN/bin/python" ] || [ ! -x "$F5/bin/python" ]; then
  say "Installing (first time only, ~15 min)"
  command -v nvidia-smi >/dev/null || { echo "No NVIDIA GPU visible. In WSL2, update the Windows NVIDIA driver; do not install a driver inside Ubuntu."; exit 1; }
  nvidia-smi --query-gpu=name,memory.total --format=csv
  sudo apt-get update -qq && sudo apt-get install -y -qq git git-lfs ffmpeg libsndfile1 zip unzip >/dev/null
  git lfs install --skip-repo >/dev/null
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  export PATH="$HOME/.local/bin:$PATH"

  uv venv -q --python 3.11 "$MAIN"
  uv pip install -q --python "$MAIN/bin/python" "torch==2.7.1" "torchaudio==2.7.1" --index-url "$TORCH_INDEX"
  uv pip install -q --python "$MAIN/bin/python" -e ".[dev]" "transformers==4.46.1" soundfile soxr librosa scipy pyarrow \
      "onnxruntime==1.20.1" "onnx==1.20.1" onnxscript huggingface-hub
  PIP_INSTALL="uv pip install --python $MAIN/bin/python" bash tiny_voca_patch/setup_tiny_voca.sh "$HERE/third_party/tiny-voca"
  uv pip install -q --python "$MAIN/bin/python" "transformers==4.46.1"

  uv venv -q --python 3.11 "$F5"
  uv pip install -q --python "$F5/bin/python" "torch==2.7.1" "torchaudio==2.7.1" --index-url "$TORCH_INDEX"
  uv pip install -q --python "$F5/bin/python" "git+https://github.com/ai4bharat/IndicF5.git" soundfile soxr \
      "transformers<4.50" "numpy<=1.26.4" "pyarrow<18" "datasets<3" -e .

  "$MAIN/bin/python" -m pytest -q tests
  "$MAIN/bin/python" -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('GPU ok:', torch.cuda.get_device_name(0))"
  "$F5/bin/python" -c "import torch; assert torch.cuda.is_available(); x = torch.ones(8, device='cuda') @ torch.ones(8, device='cuda'); print('IndicF5 env GPU ok')"
  if ! "$MAIN/bin/python" -c "from huggingface_hub import hf_hub_download as d; d('ai4bharat/IndicF5', 'config.json'); d('ai4bharat/indic-conformer-600m-multilingual', 'config.json')" 2>/dev/null; then
    echo
    echo "Log in to Hugging Face first (paste your token when asked), then run this script again:"
    echo "   $MAIN/bin/huggingface-cli login"
    exit 1
  fi
  # the released English tiny-voca weights, the starting point for fine-tuning
  "$MAIN/bin/python" -c "from huggingface_hub import hf_hub_download as d; import sys; d('n4ze3m/tiny-voca', 'tiny-voca.pt', local_dir=sys.argv[1])" "$WORK"
  # clips made earlier, if any
  AUDIO_DIR="$WORK/audio-$(echo "$SPEAKER" | tr '[:upper:]' '[:lower:]')"
  if [ -n "${CARRY_AUDIO:-}" ] && [ ! -d "$AUDIO_DIR" ]; then
    cp -r "$CARRY_AUDIO" "$AUDIO_DIR"
    echo "carried over $(wc -l < "$AUDIO_DIR/generated.jsonl") clips"
  fi
  done_mark setup
fi

AUDIO="$WORK/audio-$(echo "$SPEAKER" | tr '[:upper:]' '[:lower:]')"
GEN=("$F5/bin/python" scripts/generate_indicf5.py --references "$REFS" --speaker "$SPEAKER"
     --sentences corpus/sentences.jsonl --output "$AUDIO" --nfe-step 16)
CHECK=("$MAIN/bin/python" scripts/pronunciation_check.py --sentences corpus/sentences.jsonl
       --audio "$AUDIO" --output "$WORK/review" --verdicts)

# ---------------------------------------------------------------- 1. generate
if ! is_done generate; then
  say "1/6 Generating $HOURS h of audio in your voice"
  "${GEN[@]}" --max-hours "$HOURS" 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$WORK/logs/generate.log" | { grep --line-buffered "clips" || true; }
  done_mark generate
fi

# ---------------------------------------------------------------- 2. word check + regenerate
if ! is_done check; then
  say "2/6 Checking every clip word by word, regenerating failures (2 rounds)"
  "${CHECK[@]}" 2>&1 | tee -a "$WORK/logs/check.log" | { grep --line-buffered "verdicts\|to transcribe" || true; }
  for ((round = 1; round <= REDO_ROUNDS; round++)); do
    "$MAIN/bin/python" - "$AUDIO" "$round" <<'EOF'
import json, sys
from pathlib import Path
audio, round_ = Path(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(l) for l in (audio / "rejected.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
redo = [r for r in rows if r["attempt"] < round_]
(audio / "redo.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in redo), encoding="utf-8")
print(f"round {round_}: regenerating {len(redo)} clips")
EOF
    [ -s "$AUDIO/redo.jsonl" ] || break
    "${GEN[@]}" --redo "$AUDIO/redo.jsonl" 2>&1 | tee -a "$WORK/logs/generate.log" | { grep --line-buffered "clips to\|clips," || true; }
    "${CHECK[@]}" 2>&1 | tee -a "$WORK/logs/check.log" | { grep --line-buffered "verdicts" || true; }
  done
  done_mark check
fi

# ---------------------------------------------------------------- 3. package
if ! is_done package; then
  say "3/6 Packing accepted clips"
  "$MAIN/bin/python" scripts/package_parquet.py --sentences corpus/sentences.jsonl --audio "$AUDIO" --output "$WORK/dataset" \
    | tee "$WORK/logs/package.log"
  done_mark package
fi

# ---------------------------------------------------------------- 4. features + alignment
CONFIG="$WORK/model.json"
sed "s/YASH_/${SPEAKER}_/g" configs/model.json > "$CONFIG"
if ! is_done prepare; then
  say "4/6 Extracting features (pitch tracking, CPU)"
  for split in train validation test; do
    "$MAIN/bin/python" -m tiny_voca.prepare --config $CONFIG --inputs "$WORK"/dataset/data/$split-*.parquet \
      --split $split --output "$WORK/features" --resume > "$WORK/logs/prepare-$split.log" 2>&1 &
  done
  wait
  tail -n1 "$WORK"/logs/prepare-*.log
  done_mark prepare
fi
if ! is_done annotate; then
  say "4/6 Aligning phonemes"
  "$MAIN/bin/huggingface-cli" download facebook/wav2vec2-lv-60-espeak-cv-ft > /dev/null
  "$MAIN/bin/python" -m tiny_voca.annotate --config $CONFIG --features "$WORK/features" --output "$WORK/annotations" \
    --dataset-revision gujarati-v1 --device "$DEVICE" --resume --max-weak-phone-fraction 0.45 --min-token-probability 0.35 \
    2>&1 | grep --line-buffered -v -i warn | tee "$WORK/logs/annotate.log" | { grep --line-buffered '"complete"\|aligning' || true; }
  done_mark annotate
fi

# ---------------------------------------------------------------- 5. fine-tune
RUN="$WORK/runs/finetune"
if ! is_done finetune; then
  say "5/6 Fine-tuning from the English tiny-voca weights ($STEPS steps)"
  INIT="$WORK/init.pt"
  if [ ! -f "$INIT" ]; then
    "$MAIN/bin/python" scripts/convert_english_checkpoint.py --english "$WORK/tiny-voca.pt" \
      --speakers ${SPEAKER}_NEUTRAL ${SPEAKER}_HAPPY ${SPEAKER}_SERIOUS --references "$REFS" \
      --config-out "$WORK/model-check.json" --output "$INIT"
  fi
  if [ -f "$RUN/last.pt" ]; then START=(--resume "$RUN/last.pt"); else START=(--init-from "$INIT" --new-data); fi
  REACHED=0
  [ -f "$RUN/last.pt" ] && REACHED=$("$MAIN/bin/python" -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=True)['step'])" "$RUN/last.pt")
  if [ "$REACHED" -ge "$STEPS" ] && [ -f "$RUN/inference.pt" ]; then
    echo "training already reached step $REACHED"
  else
  "$MAIN/bin/python" -m tiny_voca.train --config $CONFIG --train "$WORK/annotations/train.jsonl" \
    --validation "$WORK/annotations/validation.jsonl" --output "$RUN" --device "$DEVICE" --steps "$STEPS" \
    --batch-frames "$BATCH_FRAMES" --learning-rate 2e-4 --warmup 500 --gan-start 1500 --gan-ramp 2000 --gan-ratio 0.7 \
    --teacher-hold 1000 --teacher-ramp 3000 --teacher-final 0 --max-seconds 200000 --save-every 1000 --log-every 100 \
    "${START[@]}" 2>&1 | tee -a "$WORK/logs/train.log" | "$MAIN/bin/python" -u pipeline/train_progress.py
  fi
  [ -f "$RUN/inference.pt" ] && done_mark finetune
fi

# ---------------------------------------------------------------- 6. samples + ONNX
if ! is_done samples; then
  say "6/6 Samples and ONNX export"
  OUT="$WORK/samples"; mkdir -p "$OUT"
  TEXT="નમસ્તે! હું ગુજરાતી બોલું છું. આજે હવામાન ખૂબ સરસ છે, ચાલો ફરવા જઈએ? મને તો ખૂબ મજા આવશે!"
  for voice in NEUTRAL HAPPY SERIOUS; do
    for range in 1.0 1.2 1.3; do
      "$MAIN/bin/python" -m tiny_voca.infer --checkpoint "$RUN/inference.pt" --voice ${SPEAKER}_$voice \
        --pitch-range $range --text "$TEXT" --output "$OUT/${voice}-pitch${range}.wav" > /dev/null
    done
  done
  "$MAIN/bin/python" -m tiny_voca.export --checkpoint "$RUN/inference.pt" --output "$WORK/export/gujarati-voca.onnx"
  cp "$RUN/inference.pt" "$WORK/export/gujarati-voca.pt"
  done_mark samples
  echo "samples: $OUT"
  echo "model:   $WORK/export/"
fi
say "All done"
