"""Read the sentences in your own voice with IndicF5. GPU (T4 or better).

IndicF5 (ai4bharat/IndicF5, MIT) copies the voice AND the delivery of a short
reference clip. You give one clip per style (neutral, happy, serious, ...) plus
its exact transcript; every sentence is read once, in one style, and each style
becomes its own voice in the tiny model (e.g. YASH_NEUTRAL, YASH_HAPPY), so you
pick the emotion when it speaks.

Which style reads which sentence:
  * a sentence ending in "?" is read with the "question" clip (if you gave one)
    and filed under the NEUTRAL voice: the model learns question intonation
    from the "?" itself;
  * the rest are shared out by --weights, the same way on every run.

Writes the same layout as generate_parler.py, so filter_asr.py and
package_parquet.py work unchanged:

    audio/<VOICE>/<text_id>.flac
    audio/generated.jsonl

    python scripts/generate_indicf5.py --references refs/references.json --speaker YASH \\
        --sentences corpus/sentences.jsonl --output audio

references.json:  {"neutral": {"audio": "neutral.wav", "text": "..."}, "happy": {...}, ...}
(audio paths are relative to the json file). IndicF5's terms allow cloning only
voices you have explicit permission to clone: your own, or someone who agreed.
"""

import argparse
from collections import Counter
import contextlib
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from gujarati_voca import respell
from gujarati_voca.audio import SAMPLE_RATE

MODEL = "ai4bharat/IndicF5"


def style_for(sentence, styles, weights):
    if sentence["text"].rstrip().endswith("?") and "question" in styles:
        return "question", "neutral"
    if sentence["text"].rstrip().endswith("!") and "happy" in styles:      # exclamations sound excited
        return "happy", "happy"
    names = [name for name in weights if name in styles and name != "question"]
    total = sum(weights[name] for name in names)
    point = int(hashlib.sha256(sentence["text_id"].encode()).hexdigest()[:8], 16) / 0xFFFFFFFF * total
    for name in names:
        point -= weights[name]
        if point <= 0:
            return name, name
    return names[-1], names[-1]


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--speaker", required=True, help="voice name prefix, e.g. YASH")
    parser.add_argument("--sentences", type=Path, default=Path("corpus/sentences.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("audio"))
    parser.add_argument("--weights", default="neutral=0.5,happy=0.25,serious=0.25",
                        help="share of the non-question sentences each style reads")
    parser.add_argument("--limit", type=int, default=0, help="only the first N clips (quick test)")
    parser.add_argument("--every-style", action="store_true",
                        help="with --limit: read each test sentence in every style, to compare them")
    parser.add_argument("--redo", type=Path, help="jsonl of clip ids to generate again with a new seed")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th sentence starting at i; i,j/n takes several shares (a faster GPU takes more)")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--cfg", type=float, default=2.0,
                        help="guidance strength: how closely the delivery follows the reference clip (IndicF5 default 2.0)")
    parser.add_argument("--nfe-step", type=int, default=32, help="sampling steps: 32 is IndicF5's default, 16 is about twice as fast")
    parser.add_argument("--max-hours", type=float, default=0,
                        help="stop once the journal holds this much audio (0 = read every sentence). The sentence list "
                             "starts with the ones that add the most new sound combinations, so stopping early keeps coverage")
    parser.add_argument("--fp16", action="store_true", help="half precision on the GPU (much faster on a T4)")
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from transformers import AutoModel

    base = args.references.parent
    references = json.loads(args.references.read_text(encoding="utf-8"))
    # A style is one clip {"audio", "text"} or several takes [{...}, {...}]: takes
    # are used in turn, so the intonation varies from sentence to sentence.
    references = {style: spec if isinstance(spec, list) else [spec] for style, spec in references.items()}
    for style, takes in references.items():
        for spec in takes:
            spec["path"] = str((base / spec["audio"]).resolve())
            if not Path(spec["path"]).is_file():
                raise SystemExit(f"reference clip for {style!r} not found: {spec['path']}")
    weights = {k: float(v) for k, v in (item.split("=") for item in args.weights.split(","))}
    if not any(name in references for name in weights):
        raise SystemExit(f"none of the weighted styles {list(weights)} has a reference clip")
    speaker = args.speaker.upper()

    sentences = read_jsonl(args.sentences)
    picks, count = args.shard.split("/")
    count, picks = int(count), {int(x) for x in picks.split(",")}      # "0,1/3": two of three shares
    log_path = args.output / "generated.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)
    done = {row["id"]: row for row in read_jsonl(log_path)}
    redo = {row["id"] for row in read_jsonl(args.redo)} if args.redo else set()

    jobs = []
    for number, sentence in enumerate(sentences):
        # split by id, not position, so inserting sentences never moves work between machines
        if int(hashlib.sha256(sentence["text_id"].encode()).hexdigest()[:8], 16) % count not in picks:
            continue
        if args.every_style:
            pairs = [(style, style) for style in references]
        else:
            pairs = [style_for(sentence, references, weights)]
        for reference, label in pairs:
            voice = f"{speaker}_{label.upper()}"
            clip = f"{sentence['text_id']}_{voice}"
            if redo and clip not in redo:          # --redo regenerates only the listed clips
                continue
            if clip in done and clip not in redo:
                continue
            attempt = done[clip]["attempt"] + 1 if clip in done else 0
            jobs.append({"id": clip, "text_id": sentence["text_id"], "text": sentence["text"], "voice": voice,
                         "reference": reference, "attempt": attempt, "seed": args.seed + 1000 * attempt + number})
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} clips to generate ({len(done)} already in the journal); "
          f"styles: {dict(Counter(j['voice'] for j in jobs))}", flush=True)
    if not jobs:
        return

    device = os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).to(device).eval()
    # Call IndicF5's internals instead of model(...): its wrapper re-processes the
    # reference clip and runs a slow CPU silence pass on every call. Silence and
    # loudness are handled later by package_parquet.py.
    from f5_tts.infer.utils_infer import infer_process, preprocess_ref_audio_text
    prepared = {style: [preprocess_ref_audio_text(spec["path"], spec["text"], show_info=lambda *a: None) for spec in takes]
                for style, takes in references.items()}
    fp16 = args.fp16 and device == "cuda"
    precision = (lambda: torch.autocast("cuda", dtype=torch.float16)) if fp16 else contextlib.nullcontext
    if fp16:
        # Only the speech model runs in half precision. The Vocos vocoder's
        # complex inverse STFT overflows in float16, so it stays in float32.
        decode = model.vocoder.decode

        def decode_float32(mel):
            with torch.autocast("cuda", enabled=False):
                return decode(mel.float())
        model.vocoder.decode = decode_float32
    print(f"sampling steps {args.nfe_step}, {'float16' if fp16 else 'float32'}", flush=True)
    failed = 0

    already = sum(row.get("seconds", 0) for row in done.values() if row["id"] not in redo) / 3600
    if args.max_hours and already >= args.max_hours:
        print(f"the journal already holds {already:.2f} h, the target is {args.max_hours} h: nothing to do")
        return
    started, produced = time.time(), 0.0
    with log_path.open("a", encoding="utf-8") as log:
        for number, job in enumerate(jobs, 1):
            takes = prepared[job["reference"]]
            take = int(hashlib.sha256(f"{job['text_id']}:{job['attempt']}".encode()).hexdigest()[:8], 16) % len(takes)
            ref_audio, ref_text = takes[take]
            torch.manual_seed(job["seed"])
            with torch.inference_mode(), precision():
                wave, _, _ = infer_process(ref_audio, ref_text, respell(job["text"]), model.ema_model, model.vocoder,
                                           mel_spec_type="vocos", speed=1.0, device=device,
                                           nfe_step=args.nfe_step, cfg_strength=args.cfg, show_info=lambda *a: None)
            wave = np.asarray(wave, dtype=np.float32).reshape(-1)
            if wave.size < SAMPLE_RATE // 4 or not np.isfinite(wave).all():
                failed += 1                 # not journalled: the next run tries it again
                print(f"{job['id']}: no usable audio ({wave.size} samples, finite={bool(np.isfinite(wave).all())})", flush=True)
                continue
            path = args.output / job["voice"] / f"{job['text_id']}.flac"
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, np.clip(wave, -1, 1), SAMPLE_RATE, subtype="PCM_16")
            seconds = len(wave) / SAMPLE_RATE
            produced += seconds
            log.write(json.dumps({"id": job["id"], "text_id": job["text_id"], "voice": job["voice"],
                                  "reference": job["reference"], "take": take, "batch_seed": job["seed"],
                                  "attempt": job["attempt"], "seconds": round(seconds, 3)}, ensure_ascii=False) + "\n")
            if args.max_hours and already + produced / 3600 >= args.max_hours:
                log.flush()
                print(f"reached {args.max_hours} h of audio ({number} clips this run); stopping", flush=True)
                break
            if number % 10 == 0 or number == len(jobs):
                log.flush()
                elapsed = time.time() - started
                print(f"{number}/{len(jobs)} clips, {produced / 3600:.2f} h audio, "
                      f"{produced / max(elapsed, 1e-6):.1f}x real time", flush=True)


if __name__ == "__main__":
    main()
