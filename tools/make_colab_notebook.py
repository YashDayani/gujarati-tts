"""Writes notebooks/colab_run.ipynb: the whole pipeline on a Colab T4, driving
pipeline/run_all.sh. Run this file to regenerate it."""
import json
from pathlib import Path

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


md("""
# Gujarati TTS: train your own voice on a Colab T4

This notebook runs the whole remaining pipeline on one GPU, using the same script
as the Windows/Linux setup (`pipeline/run_all.sh`):

1. generate about 2 hours of Gujarati speech in the voice of your reference clips (`voice/`)
2. check every clip word by word and regenerate failures
3. pack clips, 4. extract features and align phonemes
5. fine-tune from the English tiny-voca weights, 6. samples + ONNX export

**Everything is saved to Google Drive.** If Colab disconnects or the session ends,
start a new T4 session and run the cells again from the top: finished work is
skipped and it continues where it stopped.

**Before you start**
- Runtime → Change runtime type → **T4 GPU**.
- To use **your own voice**, record the clips in `docs/RECORD_YOUR_VOICE.md`, upload them to
  `My Drive/gujarati-voice/` with their `references.json`, and set `VOICE_REFS` in cell 2.
  Without that, the voice in this repository's `voice/` folder is used.
- Your Hugging Face account must have accepted the terms of
  [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) and
  [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
  (automatic approval). Cell 3 asks for its token.

Rough time on a T4: setup ~15 min per session, generation ~3 h, checking and regenerating ~2 h, features and alignment ~30 min, fine-tuning ~6–8 h.
""")
code("""
# 1. GPU and Google Drive
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
""")
code("""
# 2. Get the code (and update it on later runs)
import os
!test -d /content/gujarati-tts && git -C /content/gujarati-tts pull -q || git clone -q --depth 1 https://github.com/YashDayani/gujarati-tts /content/gujarati-tts
# os.environ['VOICE_REFS'] = '/content/drive/MyDrive/gujarati-voice/references.json'   # your own voice
os.environ['WORK'] = '/content/drive/MyDrive/gujarati-voice-work'   # all results live on Drive
os.environ['DEVICE'] = 'cuda'
""")
code("""
# 3. Hugging Face login (paste a token from huggingface.co -> Settings -> Access Tokens)
from huggingface_hub import notebook_login
notebook_login()
""")
md("""
## Run everything

This cell runs for hours. Its output shows each step and the progress. If the
session ends, start a new T4 session and run cells 1–4 again.
""")
code("""
# 4. Run (or continue) the pipeline
!cd /content/gujarati-tts && bash pipeline/run_all.sh
""")
code("""
# Status at any time
!cd /content/gujarati-tts && bash pipeline/run_all.sh status
""")
md("""
## Listen

`pitch1.0` is the model as trained; `pitch1.2` / `pitch1.3` widen its intonation (livelier).
""")
code("""
import glob
from IPython.display import Audio, display
for path in sorted(glob.glob(os.environ['WORK'] + '/samples/*.wav')):
    print(os.path.basename(path)); display(Audio(path))
print('Model files:', os.listdir(os.environ['WORK'] + '/export'))
""")

notebook = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}
for cell in notebook["cells"]:
    lines = cell["source"].split("\n")
    cell["source"] = [line + "\n" for line in lines[:-1]] + [lines[-1]]
out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_run.ipynb"
out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", out)
