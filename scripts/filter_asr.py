"""Check every generated clip by transcribing it back. GPU recommended.

Parler-TTS sometimes skips or repeats words, mumbles, or trails off. Each clip
is transcribed with Meta's MMS model (facebook/mms-1b-all, Gujarati adapter,
CC BY-NC 4.0: used here only to score the data, nothing of it is in the TTS
model) and compared with the sentence it should say.

    audio/asr.jsonl        {"id", "cer", "transcript", "seconds", "chars_per_second"}  resumable
    audio/rejected.jsonl   clips that failed: feed to generate_parler.py --redo
    audio/accepted.jsonl   clips that passed: input of package_parquet.py

    python scripts/filter_asr.py --sentences corpus/sentences.jsonl --audio audio

MMS is not perfect on Gujarati either, so a few percent CER on a good clip is
normal. Look at the printed percentiles before changing --max-cer.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gujarati_voca.audio import character_error_rate, comparable

ASR_MODEL = "facebook/mms-1b-all"


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", type=Path, default=Path("corpus/sentences.jsonl"))
    parser.add_argument("--audio", type=Path, default=Path("audio"))
    parser.add_argument("--max-cer", type=float, default=0.15, help="MMS itself misreads about 5%% of characters on clean Gujarati")
    parser.add_argument("--min-chars-per-second", type=float, default=4.0, help="slower means long pauses or mumbling (seconds include Parler's silence)")
    parser.add_argument("--max-chars-per-second", type=float, default=20.0, help="faster means skipped words")
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC
    from gujarati_voca.audio import resample

    texts = {row["text_id"]: row["text"] for row in read_jsonl(args.sentences)}
    generated = {row["id"]: row for row in read_jsonl(args.audio / "generated.jsonl")}   # last attempt wins
    scores_path = args.audio / "asr.jsonl"
    scored = {(row["id"], row["attempt"]): row for row in read_jsonl(scores_path)}
    todo = [g for g in generated.values() if (g["id"], g["attempt"]) not in scored]
    print(f"{len(todo)} clips to transcribe, {len(scored)} already scored", flush=True)

    if todo:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        processor = AutoProcessor.from_pretrained(ASR_MODEL, target_lang="guj")
        model = Wav2Vec2ForCTC.from_pretrained(ASR_MODEL, target_lang="guj", ignore_mismatched_sizes=True)
        model = model.to(device).eval()
        if device == "cuda":
            model = model.half()
        with scores_path.open("a", encoding="utf-8") as log:
            for start in range(0, len(todo), args.batch_size):
                batch = todo[start:start + args.batch_size]
                waves = []
                for clip in batch:
                    wave, rate = sf.read(args.audio / clip["voice"] / f"{clip['text_id']}.flac", dtype="float32")
                    waves.append(resample(wave, rate, 16000))
                inputs = processor(waves, sampling_rate=16000, return_tensors="pt", padding=True).to(device)
                with torch.inference_mode():
                    logits = model(inputs.input_values.to(model.dtype), attention_mask=inputs.get("attention_mask")).logits
                transcripts = processor.batch_decode(logits.argmax(-1))
                for clip, wave, transcript in zip(batch, waves, transcripts):
                    text = texts[clip["text_id"]]
                    seconds = len(wave) / 16000
                    row = {"id": clip["id"], "attempt": clip["attempt"], "text_id": clip["text_id"], "voice": clip["voice"],
                           "cer": round(character_error_rate(text, transcript), 4), "transcript": transcript,
                           "seconds": round(seconds, 3), "chars_per_second": round(len(comparable(text)) / max(seconds, 1e-3), 2)}
                    scored[(row["id"], row["attempt"])] = row
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                log.flush()
                print(f"{start + len(batch)}/{len(todo)}", flush=True)

    latest = [scored[(g["id"], g["attempt"])] for g in generated.values() if (g["id"], g["attempt"]) in scored]
    for row in latest:      # rescored every run, so a change to the comparison needs no new transcription
        row["cer"] = round(character_error_rate(texts[row["text_id"]], row["transcript"]), 4)
    accepted, rejected = [], []
    for row in latest:
        reasons = []
        if row["cer"] > args.max_cer:
            reasons.append("cer")
        if not args.min_chars_per_second <= row["chars_per_second"] <= args.max_chars_per_second:
            reasons.append("speaking_rate")
        if row["seconds"] > args.max_seconds:
            reasons.append("too_long")
        (rejected if reasons else accepted).append({**row, "reasons": reasons})
    for name, rows in (("accepted", accepted), ("rejected", rejected)):
        with (args.audio / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    cer = np.array([row["cer"] for row in latest])
    summary = {"clips": len(latest), "accepted": len(accepted), "rejected": len(rejected),
               "accepted_hours": round(sum(r["seconds"] for r in accepted) / 3600, 2),
               "cer_percentiles": {p: round(float(np.percentile(cer, p)), 4) for p in (10, 25, 50, 75, 90, 95, 99)} if cer.size else {},
               "rejected_by_reason": {k: sum(k in r["reasons"] for r in rejected) for k in ("cer", "speaking_rate", "too_long")},
               "accepted_by_voice": {v: sum(r["voice"] == v for r in accepted) for v in sorted({r["voice"] for r in latest})}}
    (args.audio / "filter_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
