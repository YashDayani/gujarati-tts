"""Build the Gujarati sentence list that the voices will read.

Sources (both allow reuse with attribution):
  * Gujarati Wikipedia, wikimedia/wikipedia 20231101.gu   CC BY-SA 4.0
  * Sangraha verified Gujarati web text, ai4bharat/sangraha  CC BY 4.0

Steps: split into sentences, keep clean readable ones, expand numbers to words,
drop duplicates and bot-made template sentences (Gujarati Wikipedia has
thousands of near-identical village stubs), then pick a set that covers as many
different phone pairs as possible, so the model hears every sound in many
contexts.

Output: corpus/sentences.jsonl, one {"text_id", "text", "split", "source", ...}
per line. Every sentence is later read by both voices.

    python scripts/build_corpus.py --output corpus --train 7500
"""

import argparse
from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path
import random
import re
import unicodedata

from gujarati_voca import NothingToPronounce, normalize, pieces
from gujarati_voca.phonemizer import LETTER_NAMES

SOURCES = {
    "wikipedia": {"repo": "wikimedia/wikipedia", "files": ["20231101.gu/train-00000-of-00001.parquet"],
                  "column": "text", "license": "CC BY-SA 4.0",
                  "url": "https://huggingface.co/datasets/wikimedia/wikipedia"},
    "sangraha": {"repo": "ai4bharat/sangraha", "files": ["verified/guj/data-0.parquet"],
                 "column": "text", "license": "CC BY 4.0",
                 "url": "https://huggingface.co/datasets/ai4bharat/sangraha"},
}
GUJARATI = re.compile(r"[઀-૿]")
ALLOWED = re.compile(r"^[઀-૿‌‍0-9 ,.?!;:\"'()—…%\-]+$")
SENTENCE_END = re.compile(r"(?<=[.?!।])\s+")
# A dependent sign that does not follow a consonant: text converted from old
# Gujarati fonts (કેટલેાક for કેટલોક, સિૃથતિ). Signs may be followed only by a nasal mark.
SIGNS = "\u0abe-\u0acc\u0acd\u0ae2\u0ae3"
BROKEN = re.compile(f"[{SIGNS}][{SIGNS}]|(?:^|[^\u0a95-\u0ab9\u0abc])[{SIGNS}]")
ABBREVIATIONS = {"નં", "ડૉ", "ડો", "પ્રો", "સ્વ", "શ્રી", "કિમી", "રૂ", "સે", "મિ", "ઈ.સ", "તા"} | set(LETTER_NAMES.values())
# A sentence starting with these is usually the tail of a longer one.
FRAGMENT_STARTS = {"અને", "અથવા", "કે", "પણ", "તેથી", "જેથી", "એટલે", "કારણ", "પરંતુ", "તથા", "તો"}
WORD = re.compile(r"[\u0A80-\u0AFF\u200c\u200d]+")


def documents(source, limit):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    spec = SOURCES[source]
    seen = 0
    for name in spec["files"]:
        path = hf_hub_download(spec["repo"], name, repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=[spec["column"]]):
            for text in batch.column(0).to_pylist():
                yield text
                seen += 1
                if limit and seen >= limit:
                    return


def candidate_sentences(text):
    for paragraph in text.split("\n"):
        paragraph = unicodedata.normalize("NFC", paragraph).strip()
        if not paragraph:
            continue
        for sentence in SENTENCE_END.split(paragraph):
            yield sentence.strip()


def clean(sentence, min_chars, max_chars):
    """The sentence ready to be read aloud, or None."""
    sentence = sentence.replace("।", ".").strip(" -—")
    if not (min_chars <= len(sentence) <= max_chars) or not ALLOWED.match(sentence):
        return None
    sentence = re.sub(r"\s+([,.?!;:])", r"\1", sentence)          # "છે ?" -> "છે?"
    sentence = re.sub(r"([.?!])[.?!]+$", r"\1", sentence)           # "હતા.." -> "હતા."
    if sentence[-1] not in ".?!":
        return None
    letters = [c for c in sentence if not c.isspace()]
    if sum(bool(GUJARATI.match(c)) for c in letters) / len(letters) < 0.85:
        return None
    if sentence.count('"') % 2 or sentence.count("(") != sentence.count(")"):
        return None
    if BROKEN.search(sentence) or sentence.rstrip(".?!").split()[-1] in ABBREVIATIONS:
        return None
    if re.search(r"(.)\1{3,}", sentence) or re.search(r"[.?!]\s*[.?!]", sentence[:-1]):
        return None
    words = sentence.split()
    if not 4 <= len(words) <= 32 or max(len(w) for w in words) > 24:
        return None
    if re.search(r"[\u0A80-\u0AFF]\.[\u0A80-\u0AFF]", sentence):   # abbreviations (દા.ત., કિ.મી.) get read letter by letter
        return None
    if re.search(r"[0-9૦-૯][.?!]$", sentence):        # cut off at a decimal point ("ઘટીને 3.")
        return None
    if not GUJARATI.match(sentence[0]) or sentence.split()[0] in FRAGMENT_STARTS or '"' in sentence:
        return None
    text = normalize(sentence)                       # numbers -> words: the voices read exactly this
    text = re.sub(r"\s+([,.?!;:])", r"\1", text)
    if re.search(r"[A-Za-z0-9]", text) or len(text) > max_chars * 1.6:
        return None
    return text


def phones_of(text):
    try:
        result = pieces(text)
    except (NothingToPronounce, ValueError):
        return None
    phones = []
    for punctuation, value in result:
        if not punctuation:
            for word in value:
                phones += ["#"] + [p for p, _ in word]
    return phones + ["#"]


def template_key(text):
    words = text.rstrip(".?!").split()
    return " ".join(words[:3]) + " … " + " ".join(words[-3:])


def select(candidates, count, rng):
    """Greedy cover of phone pairs. Each new occurrence of a pair is worth less
    (1 / (1 + times already chosen)), so common pairs stop dominating once seen."""
    chosen, counts = [], Counter()

    def gain(item):
        pairs = item["pairs"]
        return sum(1.0 / (1 + counts[p]) for p in pairs) / max(len(pairs), 1)

    heap = [(-gain(c), rng.random(), i) for i, c in enumerate(candidates)]
    heapq.heapify(heap)
    while heap and len(chosen) < count:
        _, tie, index = heapq.heappop(heap)
        fresh = gain(candidates[index])
        if heap and fresh < -heap[0][0] - 1e-12:      # lazy greedy: score went down, re-queue
            heapq.heappush(heap, (-fresh, tie, index))
            continue
        chosen.append(candidates[index])
        counts.update(candidates[index]["pairs"])
    return chosen, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("corpus"))
    parser.add_argument("--train", type=int, default=7000, help="training sentences (each is read by both voices)")
    parser.add_argument("--validation", type=int, default=80)
    parser.add_argument("--test", type=int, default=80)
    parser.add_argument("--min-chars", type=int, default=25)
    parser.add_argument("--max-chars", type=int, default=130)
    parser.add_argument("--pool", type=int, default=120_000, help="random candidates the greedy selection looks at")
    parser.add_argument("--documents", type=int, default=0, help="per source; 0 = all")
    parser.add_argument("--min-word-count", type=int, default=8,
                        help="every word must occur this often in the usable text: drops typos, gibberish and transliterated Hindi")
    parser.add_argument("--chars-per-second", type=float, default=13.0, help="for the duration estimate only")
    parser.add_argument("--per-template", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rng = random.Random(args.seed)

    seen, templates, candidates, stats, words = set(), Counter(), [], Counter(), Counter()
    for source in SOURCES:
        for document in documents(source, args.documents):
            for raw in candidate_sentences(document):
                stats["sentences"] += 1
                text = clean(raw, args.min_chars, args.max_chars)
                if text is None:
                    continue
                key = hashlib.sha256(text.encode()).hexdigest()
                template = template_key(text)
                if key in seen or templates[template] >= args.per_template:
                    stats["duplicate"] += 1
                    continue
                seen.add(key)
                templates[template] += 1
                words.update(WORD.findall(text))
                candidates.append({"text": text, "source": source, "text_hash": key})
        stats[f"kept_{source}"] = sum(c["source"] == source for c in candidates)
        print(f"{source}: {stats[f'kept_{source}']} usable sentences", flush=True)

    common = [c for c in candidates if all(words[w] >= args.min_word_count for w in WORD.findall(c["text"]))]
    print(f"{len(common)} of {len(candidates)} sentences use only common words", flush=True)
    candidates = common
    rng.shuffle(candidates)
    keep = []
    for c in candidates[:args.validation + args.test + args.pool + args.train]:
        phones = phones_of(c["text"])
        if phones:
            c["pairs"] = list(zip(phones[:-1], phones[1:]))
            keep.append(c)
    candidates = keep
    held_out = args.validation + args.test
    if len(candidates) < held_out + args.train:
        raise SystemExit(f"only {len(candidates)} usable sentences; lower --train")
    # Questions and exclamations are rare in written text: make sure some are read.
    questions = [c for c in candidates[held_out:] if c["text"][-1] in "?!"][: max(args.train // 12, 1)]
    taken = {id(c) for c in questions}
    pool = [c for c in candidates[held_out:held_out + args.pool] if id(c) not in taken]
    chosen, counts = select(pool, args.train - len(questions), rng)
    train = questions + chosen

    args.output.mkdir(parents=True, exist_ok=True)
    rows = ([("validation", c) for c in candidates[:args.validation]]
            + [("test", c) for c in candidates[args.validation:held_out]]
            + [("train", c) for c in train])
    with (args.output / "sentences.jsonl").open("w", encoding="utf-8") as stream:
        for number, (split, c) in enumerate(rows):
            spec = SOURCES[c["source"]]
            stream.write(json.dumps({"text_id": f"gu{number:05d}", "text": c["text"], "split": split,
                                     "source": c["source"], "source_license": spec["license"],
                                     "source_url": spec["url"]}, ensure_ascii=False) + "\n")
    all_pairs = Counter(p for c in candidates for p in c["pairs"])
    hours = 2 * sum(len(c["text"]) for c in train) / args.chars_per_second / 3600
    summary = {"sentences_seen": stats["sentences"], "common_word_sentences": len(common), "selection_pool": len(candidates), "duplicates": stats["duplicate"],
               "train": len(train), "validation": args.validation, "test": args.test,
               "questions_or_exclamations": len(questions),
               "characters_train": sum(len(c["text"]) for c in train),
               "phone_pairs_covered": f"{len(counts)} of {len(all_pairs)} seen in the candidate pool",
               "estimated_training_hours_both_voices": round(hours, 1),
               "by_source": dict(Counter(c["source"] for c in train))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
