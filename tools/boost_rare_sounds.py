"""Move training sentences rich in rare sounds to the front of the list, so a
generation run that stops early (--max-hours) still hears them often enough.
Sentence ids do not change.

    python tools/boost_rare_sounds.py corpus/sentences.jsonl --budget 2400 --move 300
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from gujarati_voca import PHONES, pieces


def sounds(text):
    out = []
    for punct, value in pieces(text):
        if not punct:
            for word in value:
                out += [p for p, _ in word]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sentences", type=Path)
    parser.add_argument("--budget", type=int, default=2400, help="training sentences a run is expected to reach")
    parser.add_argument("--move", type=int, default=300, help="sentences to bring forward")
    parser.add_argument("--rare-below", type=int, default=400, help="a sound is rare below this count within the budget")
    args = parser.parse_args()
    rows = [json.loads(l) for l in args.sentences.read_text(encoding="utf-8").splitlines() if l.strip()]
    held = [r for r in rows if r["split"] != "train"]
    train = [r for r in rows if r["split"] == "train"]
    phones = {r["text_id"]: sounds(r["text"]) for r in train}
    early = Counter(p for r in train[:args.budget] for p in phones[r["text_id"]])
    rare = {p for p in PHONES if 0 < early[p] < args.rare_below or (early[p] == 0 and any(p in v for v in phones.values()))}
    later = train[args.budget:]
    score = lambda r: sum(1.0 / (1 + early[p]) for p in phones[r["text_id"]] if p in rare) / max(len(phones[r["text_id"]]), 1) ** 0.5
    chosen = sorted(later, key=score, reverse=True)[:args.move]
    picked = {r["text_id"] for r in chosen}
    new_train = chosen + [r for r in train if r["text_id"] not in picked]
    after = Counter(p for r in new_train[:args.budget] for p in phones[r["text_id"]])
    args.sentences.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held + new_train), encoding="utf-8")
    print("rare sounds within the first", args.budget, "training sentences, before -> after:")
    for p in sorted(rare, key=lambda p: early[p]):
        print(f"   {p:4s} {early[p]:4d} -> {after[p]:4d}")


if __name__ == "__main__":
    main()
