"""Try the Gujarati voice model in your browser. Runs on your computer only.

    bash demo/start.sh        (Mac / Linux)      demo\\start.bat   (Windows)
    # or, with the requirements installed:  python demo/app.py   -> http://localhost:8765

Uses models/gujarati-voca.pt and models/gujarati-voca.onnx (MODEL_DIR to change).
"""
import io
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("TINY_VOCA_FRONTEND", "gujarati")
HERE = Path(__file__).resolve().parent
for code in ("src", "vendor"):                              # gujarati_voca and the patched tiny_voca
    sys.path.insert(0, str(HERE.parent / code))

import numpy as np                                          # noqa: E402
import soundfile as sf                                      # noqa: E402
import torch                                                # noqa: E402
from tiny_voca.infer import (PEAK, finished, limit_peak, load_model,  # noqa: E402
                             sentences, shorter, speak_text)
from tiny_voca.text import NothingToPronounce, phonemize   # noqa: E402

MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE.parent / "models")).expanduser()
PORT = int(os.environ.get("PORT", "8765"))

# The pronunciation list is part of the front end's fingerprint. Loading without the
# check lets you hear a newly added fix before retraining (the model has learned every sound).
try:
    torch_model = load_model(MODEL_DIR / "gujarati-voca.pt")
except ValueError as error:
    print(f"note: {error}; the pronunciation rules or list changed since training, loading anyway")
    torch_model = load_model(MODEL_DIR / "gujarati-voca.pt", check_frontend=False)
VOICES = list(torch_model.config.speakers)
RATE = torch_model.config.sample_rate

onnx_session, onnx_error = None, None
try:
    import onnxruntime as ort
    onnx_session = ort.InferenceSession(str(MODEL_DIR / "gujarati-voca.onnx"), providers=["CPUExecutionProvider"])
    ONNX_LIMIT = json.loads((MODEL_DIR / "gujarati-voca.json").read_text())["max_tokens"] - 12
except Exception as error:                                  # the page still works with PyTorch only
    onnx_error = str(error)


def speak_onnx(text, voice, speed, pitch_shift, pitch_range):
    """Same sentence splitting as tiny_voca.infer.speak_text, one ONNX call per piece."""
    waves, spoken = [], []
    voice_id = np.array([VOICES.index(voice)], dtype=np.int64)
    one = lambda value: np.array([value], dtype=np.float32)

    def read(piece):
        try:
            phones = phonemize(piece)
        except NothingToPronounce:
            return
        if len(phones) <= ONNX_LIMIT:
            audio, _ = onnx_session.run(None, {
                "tokens": np.array([phones.ids], dtype=np.int64), "stress": np.array([phones.stress], dtype=np.int64),
                "voice": voice_id, "speed": one(speed), "pitch_shift": one(pitch_shift), "pitch_range": one(pitch_range)})
            waves.append(torch.from_numpy(audio.reshape(-1).astype(np.float32)))
            spoken.append(phones)
            return
        for part in shorter(piece):
            read(part)

    for sentence in sentences(finished(text)):
        read(sentence)
    if not waves:
        raise NothingToPronounce("nothing in the text could be read: this model reads Gujarati only")
    return limit_peak(torch.cat(waves), PEAK), spoken


def synthesize(request):
    text = str(request.get("text", "")).strip()[:2000]
    voice = request.get("voice") if request.get("voice") in VOICES else VOICES[0]
    speed = min(max(float(request.get("speed", 1.0)), 0.5), 2.0)
    pitch_range = min(max(float(request.get("pitch_range", 1.0)), 0.5), 2.0)
    pitch_shift = min(max(float(request.get("pitch_shift", 0.0)), -12), 12) * 0.058   # semitones -> log F0
    engine = "onnx" if request.get("engine") == "onnx" and onnx_session else "pytorch"
    started = time.perf_counter()
    if engine == "onnx":
        wave, spoken = speak_onnx(text, voice, speed, pitch_shift, pitch_range)
    else:
        with torch.inference_mode():
            wave, spoken = speak_text(torch_model, text, voice, speed, pitch_shift, pitch_range=pitch_range)
    took = time.perf_counter() - started
    buffer = io.BytesIO()
    sf.write(buffer, wave.numpy(), RATE, format="WAV", subtype="PCM_16")
    seconds = len(wave) / RATE
    info = {"engine": engine, "seconds": round(seconds, 2), "took": round(took, 2),
            "phones": [" ".join(p.symbols) for p in spoken]}
    return buffer.getvalue(), info


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, kind, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            info = {"voices": VOICES, "onnx": onnx_session is not None, "onnx_error": onnx_error,
                    "model_dir": str(MODEL_DIR)}
            self._send(200, json.dumps(info).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/speak":
            return self._send(404, b"not found", "text/plain")
        try:
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            audio, info = synthesize(request)
        except NothingToPronounce:
            return self._send(400, json.dumps({"error": "Type some Gujarati text: this model reads Gujarati only."}).encode(),
                              "application/json")
        except Exception as error:
            return self._send(500, json.dumps({"error": str(error)}).encode(), "application/json")
        self._send(200, audio, "audio/wav", [("X-Info", json.dumps(info, ensure_ascii=True))])

    def log_message(self, format, *args):
        pass


if __name__ == "__main__":
    print(f"models from {MODEL_DIR}  voices {VOICES}  onnx {'ok' if onnx_session else onnx_error}")
    print(f"open http://localhost:{PORT}")
    sys.stdout.flush()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
