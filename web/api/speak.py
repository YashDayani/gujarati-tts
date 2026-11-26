"""POST /api/speak  {"text", "voice", "speed", "pitch_range", "pitch_shift"}  ->  audio/wav

The online demo's speech endpoint: the ONNX model and the Gujarati phonemizer, no PyTorch,
so it fits in a small serverless function. Built into a deployable folder by web/build.sh.
"""
import io
import json
import os
import re
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))
os.environ.setdefault("TINY_VOCA_FRONTEND", "gujarati")

import numpy as np                                          # noqa: E402
import onnxruntime as ort                                   # noqa: E402
from tiny_voca.text import NothingToPronounce, phonemize   # noqa: E402

META = json.loads((ROOT / "model" / "gujarati-voca.json").read_text())
VOICES = META["voices"]
RATE = META["sample_rate"]
LIMIT = META["max_tokens"] - 12
MAX_CHARS = 600                      # keeps the response far below the 4.5 MB body limit
options = ort.SessionOptions()
options.intra_op_num_threads = 1
SESSION = ort.InferenceSession(str(ROOT / "model" / "gujarati-voca.onnx"), options, providers=["CPUExecutionProvider"])

# Sentence splitting, as in tiny_voca.infer (which imports torch, so it is repeated here).
_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?…।])|(?<=[.!?…।]["')\]]))\s+(?=["'(\[]?[A-Z0-9઀-૿])""")
_CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")


def sentences(text):
    parts = _SENTENCE_END.split(_SPACE.sub(" ", text).strip())
    return [part for part in parts if any(char.isalnum() for char in part)]


def finished(text):
    body = text.rstrip()
    return body if body[-1:] in tuple(".!?…,;:।\"'”’)]»") else body + "."


def shorter(text):
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])] if len(words) > 1 else []


def speak(text, voice, speed, pitch_shift, pitch_range):
    waves, phones_out = [], []
    one = lambda value: np.array([value], dtype=np.float32)

    def read(piece):
        try:
            phones = phonemize(piece)
        except NothingToPronounce:
            return
        if len(phones) <= LIMIT:
            audio, _ = SESSION.run(None, {
                "tokens": np.array([phones.ids], np.int64), "stress": np.array([phones.stress], np.int64),
                "voice": np.array([VOICES.index(voice)], np.int64), "speed": one(speed),
                "pitch_shift": one(pitch_shift), "pitch_range": one(pitch_range)})
            waves.append(audio.reshape(-1))
            phones_out.append(" ".join(phones.symbols))
            return
        for part in shorter(piece):
            read(part)

    for sentence in sentences(finished(text)):
        read(sentence)
    if not waves:
        raise NothingToPronounce("nothing to read")
    audio = np.concatenate(waves)
    peak = float(np.abs(audio).max())
    if peak > 0.99:
        audio = audio * (0.99 / peak)
    return audio, phones_out


def to_wav(audio):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


class handler(BaseHTTPRequestHandler):
    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json(200, {"voices": VOICES, "max_chars": MAX_CHARS})

    def do_POST(self):
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 20000)
            request = json.loads(self.rfile.read(length) or b"{}")
            text = str(request.get("text", "")).strip()
            if not text:
                return self._json(400, {"error": "Type some Gujarati text."})
            if not re.search("[઀-૿]", text):
                return self._json(400, {"error": "Type some Gujarati text: this model reads Gujarati script only."})
            if len(text) > MAX_CHARS:
                return self._json(400, {"error": f"Please keep it under {MAX_CHARS} characters."})
            voice = request.get("voice") if request.get("voice") in VOICES else VOICES[0]
            clamp = lambda key, default, low, high: min(max(float(request.get(key, default)), low), high)
            started = time.perf_counter()
            audio, phones = speak(text, voice, clamp("speed", 1.0, 0.5, 2.0),
                                  clamp("pitch_shift", 0.0, -12, 12) * 0.058, clamp("pitch_range", 1.0, 0.5, 2.0))
            took = time.perf_counter() - started
        except NothingToPronounce:
            return self._json(400, {"error": "Type some Gujarati text: this model reads Gujarati script only."})
        except (ValueError, TypeError):
            return self._json(400, {"error": "Invalid request."})
        body = to_wav(audio)
        info = {"seconds": round(len(audio) / RATE, 2), "took": round(took, 2), "phones": phones}
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Info", json.dumps(info, ensure_ascii=True))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
