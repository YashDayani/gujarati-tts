"""Small audio and scoring helpers shared by the data scripts. numpy only."""

import re
import unicodedata

import numpy as np

SAMPLE_RATE = 24000


def resample(wave, source_rate, target_rate=SAMPLE_RATE):
    if source_rate == target_rate:
        return np.asarray(wave, dtype=np.float32)
    import soxr
    return soxr.resample(np.asarray(wave, dtype=np.float32), source_rate, target_rate, quality="VHQ").astype(np.float32)


def trim_silence(wave, rate=SAMPLE_RATE, keep_ms=120, below_peak_db=40.0, window_ms=10):
    """Cut leading and trailing silence, leaving ``keep_ms`` around the speech.
    Parler-TTS often adds up to a second of either."""
    window = max(int(rate * window_ms / 1000), 1)
    frames = len(wave) // window
    if frames < 3:
        return wave
    energy = (wave[:frames * window].reshape(frames, window) ** 2).mean(1)
    level = 10 * np.log10(np.maximum(energy, 1e-12))
    loud = np.flatnonzero(level > level.max() - below_peak_db)
    if not loud.size:
        return wave
    keep = int(rate * keep_ms / 1000)
    start = max(loud[0] * window - keep, 0)
    end = min((loud[-1] + 1) * window + keep, len(wave))
    return wave[start:end]


def normalize_loudness(wave, target_db=-20.0, peak=0.95):
    """Same speech level in every clip: RMS of the voiced part to ``target_db``
    dBFS, then scaled down if that would push a sample past ``peak``."""
    wave = np.asarray(wave, dtype=np.float32)
    frame = 480
    frames = len(wave) // frame
    if frames:
        energy = (wave[:frames * frame].reshape(frames, frame) ** 2).mean(1)
        active = energy[energy > energy.max() * 1e-3]
        rms = float(np.sqrt(active.mean())) if active.size else float(np.sqrt((wave ** 2).mean()))
    else:
        rms = float(np.sqrt((wave ** 2).mean()))
    if rms < 1e-6:
        raise ValueError("silent audio")
    wave = wave * (10 ** (target_db / 20) / rms)
    loudest = float(np.abs(wave).max())
    return wave * (peak / loudest) if loudest > peak else wave


_SAME_SOUND = str.maketrans({"ઈ": "ઇ", "ી": "િ", "ઊ": "ઉ", "ૂ": "ુ", "ઁ": "ં", "ૅ": "ે", "ૉ": "ો", "ઑ": "ઓ", "ઍ": "એ"})


def comparable(text):
    """Text reduced to what an ASR transcript can be fairly compared on: no
    punctuation, no spaces (word splits differ), long and short i/u merged
    (Gujarati speakers do not distinguish them and spellings vary).

    The MMS recogniser sometimes writes numbers as digits ("12" for બાર): a
    stand-alone number is turned back into words; a digit glued to letters is
    an artefact and is dropped."""
    from .numbers import number_words
    text = unicodedata.normalize("NFC", text).translate(_SAME_SOUND)
    text = re.sub(r"(?<!\S)[0-9૦-૯]+(?!\S)", lambda m: number_words(m.group()), text)
    return re.sub(r"[^઀-૿]", "", text.replace("‌", "").replace("‍", ""))


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def character_error_rate(reference, hypothesis):
    reference, hypothesis = comparable(reference), comparable(hypothesis)
    return edit_distance(reference, hypothesis) / max(len(reference), 1)
