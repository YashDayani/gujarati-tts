# Using the model

The model files are in [`models/`](../models/):

| File | Size | For |
|---|---|---|
| `gujarati-voca.pt` | 17 MB | Python with PyTorch |
| `gujarati-voca.onnx` | 20 MB | ONNX Runtime: Python, C++, C#, Java, JavaScript, the browser, mobile |
| `gujarati-voca.json` | 4 KB | What the ONNX file needs: the symbol list, voice names, sample rate, limits |

Voices: `YASH_NEUTRAL`, `YASH_HAPPY`, `YASH_SERIOUS`. Output: 24 kHz mono.

## 1. The demo web app (easiest)

```bash
bash demo/start.sh            # Mac / Linux;  Windows: double-click demo\start.bat
```

It needs Python 3.10+. The first run installs torch, numpy, soundfile and onnxruntime into
`demo/.venv`, then opens http://localhost:8765. On the page you can:

- type text or click an example;
- choose a voice and set liveliness, speed and pitch;
- switch between the `.pt` and `.onnx` files;
- play, compare and download results.

It runs only on your computer. To use it on your phone on the same Wi-Fi, change `127.0.0.1` to `0.0.0.0` at the bottom of `demo/app.py`. Only do that on a network you trust.

## 2. Python (PyTorch)

Set up once from the repository root:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch numpy soundfile
pip install -e .                       # gujarati_voca (the phonemizer)
export PYTHONPATH=vendor               # the patched tiny_voca
export TINY_VOCA_FRONTEND=gujarati
```

From the command line:

```bash
python -m tiny_voca.infer --checkpoint models/gujarati-voca.pt --voice YASH_HAPPY \
    --pitch-range 1.2 --text "નમસ્તે! કેમ છો?" --output hello.wav
```

In code:

```python
import os
os.environ["TINY_VOCA_FRONTEND"] = "gujarati"     # before importing tiny_voca
import soundfile as sf
from tiny_voca.infer import load_model, speak_text

model = load_model("models/gujarati-voca.pt")
wave, _ = speak_text(model, "આજે હવામાન ખૂબ સરસ છે.", "YASH_NEUTRAL", pitch_range=1.2)
sf.write("out.wav", wave.numpy(), model.config.sample_rate)
```

`speak_text` takes text of any length. It splits it into sentences, cutting long ones at commas.

### The controls

| Option | Default | Effect |
|---|---|---|
| `speed` | 1.0 | Larger is faster (0.6–1.6 sounds natural) |
| `pitch_range` | 1.0 | How much the pitch moves. 1.2–1.3 sounds livelier; below 1 is flatter |
| `pitch_shift` | 0.0 | Added to log pitch. 0.058 is one semitone (±0.35 stays natural) |
| `seed` | 0 | Small variations between runs |

## 3. ONNX (any language, the browser)

The ONNX graph speaks **one sentence** per call:

| Input | Type | Shape | Meaning |
|---|---|---|---|
| `tokens` | int64 | [1, N] | Phoneme ids, from the phonemizer, including `<bos>` and `<eos>` |
| `stress` | int64 | [1, N] | From the phonemizer (`phones.stress`) |
| `voice` | int64 | [1] | Index into `voices` in `gujarati-voca.json` |
| `speed`, `pitch_shift`, `pitch_range` | float32 | [1] | As above |

| Output | Shape | Meaning |
|---|---|---|
| `audio` | [1, samples] | Float waveform at 24 kHz |
| `durations` | [1, N] | Frames per phoneme (hop 256), useful for lip-sync or highlighting |

The ids are positions in the `symbols` list of `gujarati-voca.json`. Keep each call under `max_tokens - 12` (500) symbols. Split text into sentences first.

In Python, `speak_onnx` in [`demo/app.py`](../demo/app.py) is a complete example:

```python
import os
os.environ["TINY_VOCA_FRONTEND"] = "gujarati"
import numpy as np, onnxruntime as ort, soundfile as sf
from tiny_voca.text import phonemize

phones = phonemize("કેમ છો? બધું બરાબર છે ને?")      # one sentence at a time
session = ort.InferenceSession("models/gujarati-voca.onnx")
audio, durations = session.run(None, {
    "tokens": np.array([phones.ids], np.int64), "stress": np.array([phones.stress], np.int64),
    "voice": np.array([0], np.int64),                       # 0 = YASH_NEUTRAL
    "speed": np.array([1.0], np.float32), "pitch_shift": np.array([0.0], np.float32),
    "pitch_range": np.array([1.2], np.float32)})
sf.write("out.wav", audio[0], 24000)
```

### In the browser

[onnxruntime-web](https://onnxruntime.ai/docs/tutorials/web/) runs `gujarati-voca.onnx` directly, about 20 MB to download, with WASM or WebGPU. Generating audio is fast on a laptop.

The missing piece is the **phonemizer in JavaScript**: today it exists only in Python (`src/gujarati_voca/`, about 400 lines of rules). Until it is ported, you have two options:

- run the phonemizer on a small server and send ids to the browser;
- or precompute ids for fixed sentences.

Upstream tiny-voca has a complete browser demo for English (`web/` in [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca)) that this could follow. A JS port of the phonemizer is a welcome contribution.

## Smaller files

For a smaller download, `onnxruntime.quantization.quantize_dynamic` turns the ONNX file into int8 weights at roughly a quarter of the size. It costs a little quality; listen before using it.
