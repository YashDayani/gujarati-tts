"""Add conversational sentences to the list, to make the voice livelier.

News and encyclopedia text is read in a calm, even voice, so a model trained on
it sounds flat. Spoken-style sentences (people talking to each other: "you",
"we", "let's", reactions, questions, exclamations) carry far more melody.

Scans the same text sources as build_corpus.py, keeps sentences that pass the
same cleaning and look conversational, and inserts them into the training part
of corpus/sentences.jsonl, spread evenly through the first --budget sentences
so a generation run that stops early still gets them. Existing sentence ids are
unchanged; new ones get ids gc00000, gc00001, ...

    python tools/add_conversational.py --count 1200 --budget 2400
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_corpus as bc  # noqa: E402

# Words that mark speech addressed to someone, or a spoken reaction.
SPOKEN = {"તમે", "તું", "તમને", "તને", "તમારું", "તમારી", "તમારો", "તારું", "તારી", "આપણે", "આપણું", "આપણી",
          "ચાલો", "અરે", "વાહ", "હા", "હાં", "નહીં", "બસ", "જુઓ", "સાંભળો", "કેમ", "શું", "ક્યાં", "ક્યારે",
          "કેવું", "કેવી", "ભાઈ", "બેન", "મને", "મારું", "મારી", "હું", "છું", "છો", "છીએ", "આવજો", "આભાર", "માફ"}


def spoken_score(text):
    words = re.findall(r"[઀-૿]+", text)
    hits = sum(w in SPOKEN for w in words)
    end = text.rstrip()[-1:]
    return hits + (2 if end in "?!" else 0) + (1 if "," in text else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", type=Path, default=Path("corpus/sentences.jsonl"))
    parser.add_argument("--count", type=int, default=1200)
    parser.add_argument("--budget", type=int, default=2400, help="spread the new sentences through this many training sentences")
    parser.add_argument("--min-score", type=int, default=3)
    parser.add_argument("--min-word-count", type=int, default=40)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=110)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    rows = [json.loads(l) for l in args.sentences.read_text(encoding="utf-8").splitlines() if l.strip()]
    known = {hashlib.sha256(r["text"].encode()).hexdigest() for r in rows}
    words, candidates = Counter(), []
    for source in bc.SOURCES:
        for document in bc.documents(source, 0):
            for raw in bc.candidate_sentences(document):
                text = bc.clean(raw, args.min_chars, args.max_chars)
                if text is None:
                    continue
                words.update(bc.WORD.findall(text))
                if spoken_score(text) >= args.min_score:
                    candidates.append((text, source))
    seen, picked = set(known), []
    rng.shuffle(candidates)
    templates = Counter()
    for text, source in candidates:
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in seen or any(words[w] < args.min_word_count for w in bc.WORD.findall(text)):
            continue
        template = bc.template_key(text)
        if templates[template] >= 1 or bc.phones_of(text) is None:
            continue
        seen.add(key)
        templates[template] += 1
        picked.append((text, source))
        if len(picked) >= args.count:
            break

    new = []
    for number, (text, source) in enumerate(picked):
        spec = bc.SOURCES[source]
        new.append({"text_id": f"gc{number:05d}", "text": text, "split": "train", "source": source,
                    "source_license": spec["license"], "source_url": spec["url"], "style": "conversational"})
    held = [r for r in rows if r["split"] != "train"]
    train = [r for r in rows if r["split"] == "train"]
    head, tail = train[:args.budget], train[args.budget:]
    merged, step = [], max(len(head) // max(len(new), 1), 1)
    pending = list(new)
    for index, row in enumerate(head):
        merged.append(row)
        if pending and index % step == step - 1:
            merged.append(pending.pop(0))
    merged += pending + tail
    args.sentences.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held + merged), encoding="utf-8")
    questions = sum(r["text"].endswith("?") for r in new)
    exclaims = sum(r["text"].endswith("!") for r in new)
    print(json.dumps({"added": len(new), "questions": questions, "exclamations": exclaims,
                      "candidates_seen": len(candidates), "total_sentences": len(held) + len(merged)}, ensure_ascii=False))
    for r in rng.sample(new, min(12, len(new))):
        print("  ", r["text"])


if __name__ == "__main__":
    main()
