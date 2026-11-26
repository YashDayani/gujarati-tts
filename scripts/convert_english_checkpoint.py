"""Turn the released English tiny-voca weights into a starting point for
fine-tuning a Gujarati model (tiny_voca.train --init-from ... --new-data).

What carries over and what does not:

* Everything that does not depend on the language or the voices is copied as is:
  the text encoder, duration predictor, both frame transformers and the
  source-filter waveform head (about 98% of the parameters).
* Phoneme embeddings: specials and punctuation are the same symbols in both
  inventories and are copied; each Gujarati phone starts from its closest English
  phone (ʈ from t, ɡʱ from ɡ, a from ɑː, ...). Nasal vowels start from their oral
  vowel plus a little noise so the two can drift apart.
* Voice embeddings: every new voice starts from the English voice whose pitch is
  closest to the reference clips (F2 above ~165 Hz, M2 below), plus a little noise.
* The training-only mel head and the adversarial critics are not in the released
  file; they start fresh. Use an early --gan-start so the critics warm up.

    TINY_VOCA_FRONTEND=gujarati python scripts/convert_english_checkpoint.py \\
        --english tiny-voca.pt --speakers YASH_NEUTRAL YASH_HAPPY YASH_SERIOUS \\
        --references refs/references.json --config-out configs/model-yash.json --output init-yash.pt
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import torch

if os.environ.get("TINY_VOCA_FRONTEND") != "gujarati":
    raise SystemExit("set TINY_VOCA_FRONTEND=gujarati")

from tiny_voca.config import CHECKPOINT_FORMAT, Config      # noqa: E402
from tiny_voca.model import TinyVoca                        # noqa: E402
from tiny_voca.text import SYMBOLS                          # noqa: E402

# Closest English inventory phone for each Gujarati phone.
NEAREST = {
    "k": "k", "kʰ": "k", "ɡ": "ɡ", "ɡʱ": "ɡ", "ŋ": "ŋ",
    "tʃ": "tʃ", "tʃʰ": "tʃ", "dʒ": "dʒ", "dʒʱ": "dʒ", "ɲ": "n",
    "ʈ": "t", "ʈʰ": "t", "ɖ": "d", "ɖʱ": "d", "ɳ": "n",
    "t̪": "t", "t̪ʰ": "t", "d̪": "d", "d̪ʱ": "d", "n": "n",
    "p": "p", "pʰ": "p", "b": "b", "bʱ": "b", "m": "m",
    "j": "j", "r": "ɾ", "l": "l", "ɭ": "l", "ʋ": "v",
    "ʃ": "ʃ", "s": "s", "ɦ": "h", "f": "f", "z": "z", "ɽ": "ɾ",
    "ə": "ə", "a": "ɑː", "i": "i", "u": "uː", "e": "eɪ", "o": "oʊ", "ɛ": "ɛ", "ɔ": "ɔː",
    "ə̃": "ə", "ã": "ɑː", "ĩ": "i", "ũ": "uː", "ẽ": "eɪ", "õ": "oʊ", "ɛ̃": "ɛ", "ɔ̃": "ɔː",
}
NASAL = {"ə̃", "ã", "ĩ", "ũ", "ẽ", "õ", "ɛ̃", "ɔ̃"}


def median_pitch(references):
    import librosa
    import numpy as np
    spec = json.loads(references.read_text(encoding="utf-8"))
    values = []
    takes = [take for item in spec.values() for take in (item if isinstance(item, list) else [item])]
    for item in takes:
        wave, rate = librosa.load(references.parent / item["audio"], sr=16000)
        f0, _, _ = librosa.pyin(wave, fmin=60, fmax=500, sr=rate)
        values.append(f0[~np.isnan(f0)])
    return float(np.median(np.concatenate(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--english", type=Path, required=True, help="released tiny-voca.pt")
    parser.add_argument("--speakers", nargs="+", required=True)
    parser.add_argument("--references", type=Path, help="references.json, to pick the closest English voice by pitch")
    parser.add_argument("--from-voice", choices=("F2", "M2"), help="override the automatic choice")
    parser.add_argument("--config-out", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--noise", type=float, default=0.05, help="relative noise added to copied embeddings")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    english = torch.load(args.english, map_location="cpu", weights_only=True)
    english_symbols = english["frontend"]["symbols"]
    english_voices = list(english["config"]["speakers"])
    old = english["model"]

    config = Config(**{**english["config"], "speakers": tuple(s.upper() for s in args.speakers),
                       "vocab_size": len(SYMBOLS)})
    fresh = TinyVoca(config).state_dict()

    voice = args.from_voice
    if voice is None:
        pitch = median_pitch(args.references) if args.references else None
        voice = "F2" if pitch is None or pitch >= 165 else "M2"
        print(f"reference pitch {pitch and round(pitch)} Hz -> starting voices from English {voice}")
    source = english_voices.index(voice)

    def jitter(row):
        return row + args.noise * row.norm() / row.numel() ** 0.5 * torch.randn_like(row)

    state, report = {}, {"copied": 0, "mapped": []}
    for name, tensor in fresh.items():
        if name == "tokens.weight":
            weight = tensor.clone()
            english_index = {s: i for i, s in enumerate(english_symbols)}
            for index, symbol in enumerate(SYMBOLS):
                if symbol in english_index:                     # specials and punctuation
                    weight[index] = old[name][english_index[symbol]]
                elif symbol in NEAREST:
                    row = old[name][english_index[NEAREST[symbol]]]
                    weight[index] = jitter(row) if symbol in NASAL or NEAREST.get(symbol) != symbol else row
                else:
                    raise SystemExit(f"no English counterpart for {symbol!r}")
            state[name] = weight
            report["mapped"].append(name)
        elif name in ("voices.weight", "frame_voices.weight"):
            state[name] = torch.stack([jitter(old[name][source]) for _ in config.speakers])
            report["mapped"].append(name)
        elif name in old and old[name].shape == tensor.shape:
            state[name] = old[name]
            report["copied"] += 1
        else:
            raise SystemExit(f"cannot carry over {name}: {tuple(old[name].shape) if name in old else 'missing'} "
                             f"vs {tuple(tensor.shape)}")

    config_dict = config.to_dict()
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    args.config_out.write_text(json.dumps({**asdict(config), "speakers": list(config.speakers)}, indent=1) + "\n")
    torch.save({
        "format_version": CHECKPOINT_FORMAT, "config": config_dict, "frontend": "english-tiny-voca",
        "annotation": english["annotation"], "step": 0, "datasets": [],
        # step 0 < gan_start: the trainer leaves the (absent) critics fresh.
        "recipe": {"gan_start": 1, "source": str(args.english), "english_step": english["step"], "voice": voice},
        "system": {f"model.{name}": value for name, value in state.items()},
        "critics": {}, "optimizer": {}, "critic_optimizer": {},
    }, args.output)
    total = sum(v.numel() for v in state.values())
    mapped = sum(state[n].numel() for n in report["mapped"])
    print(json.dumps({"tensors_copied": report["copied"], "remapped": report["mapped"],
                      "share_copied": round(1 - mapped / total, 4), "speakers": list(config.speakers),
                      "output": str(args.output), "config": str(args.config_out)}, indent=1))


if __name__ == "__main__":
    main()
