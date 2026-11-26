"""Compare the rule-based phonemizer with Wiktionary's Gujarati IPA.

    python tools/audit_wiktionary.py kaikki-gujarati.jsonl [--show N]

Both sides are reduced to the same plain form first (no stress, syllable dots
or tie bars; ɾ/r, ɑ/a merged; ફ's f and pʰ treated alike, since we read ફ as f
on purpose), then the differences are grouped by kind.
"""
import argparse
from collections import Counter, defaultdict
import difflib
import json
import re
import unicodedata

from gujarati_voca import NothingToPronounce, ipa  # noqa: F401

SAME = [("t͡ʃ", "tʃ"), ("d͡ʒ", "dʒ"), ("ɾ", "r"), ("ɑ̃", "ã"), ("ɑ", "a"), ("ʱ", "ʰ"), ("pʰ", "f"),
        ("ɦ", "h"), ("ʂ", "ʃ"), ("ɛː", "ɛ"), ("ɔː", "ɔ"), ("eː", "e"), ("oː", "o"), ("iː", "i"), ("uː", "u"),
        ("aː", "a"), ("ʋ", "v"), ("w", "v")]


def plain(text):
    text = unicodedata.normalize("NFC", text).strip("/[]")
    text = re.sub(r"\([^)]*\)", "", text)                       # optional sounds
    text = re.sub(r"[ˈˌ.\s‿-]", "", text)
    for a, b in SAME:
        text = text.replace(a, b)
    return text


def kind(ours, theirs):
    ops = [op for op in difflib.SequenceMatcher(None, ours, theirs).get_opcodes() if op[0] != "equal"]
    pieces = [(ours[i1:i2], theirs[j1:j2]) for _, i1, i2, j1, j2 in ops]
    if all({a, b} <= {"", "ə"} for a, b in pieces):
        return "schwa: we drop it" if any(b == "ə" for _, b in pieces) and not any(a == "ə" for a, _ in pieces) \
            else "schwa: we add it" if all(a == "ə" for a, _ in pieces) else "schwa: both"
    if all(set(a + b) <= set("̃nmŋɲɳ") for a, b in pieces):
        return "nasal"
    if all(set(a + b) <= set("ʰh") for a, b in pieces):
        return "aspiration"
    if all(set(a + b) <= set("eɛoɔəa") for a, b in pieces):
        return "vowel quality (e/ɛ, o/ɔ)"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dump")
    parser.add_argument("--show", type=int, default=12)
    args = parser.parse_args()
    pairs = {}
    for line in open(args.dump, encoding="utf-8"):
        entry = json.loads(line)
        word = entry["word"]
        if " " in word or not re.fullmatch(r"[઀-૿]+", word):
            continue
        sounds = [s["ipa"] for s in entry.get("sounds", []) if "ipa" in s]
        if sounds:
            pairs.setdefault(word, sounds)
    same, kinds, examples = 0, Counter(), defaultdict(list)
    for word, sounds in pairs.items():
        try:
            ours = plain(ipa(word))
        except ValueError:          # a lone vowel sign or mark, not a word
            continue
        options = [plain(s) for s in sounds]
        if ours in options:
            same += 1
            continue
        k = kind(ours, options[0])
        kinds[k] += 1
        examples[k].append(f"{word}  ours={ours}  wiktionary={options[0]}")
    print(f"{len(pairs)} words with IPA; identical: {same} ({same / len(pairs):.1%})")
    for k, n in kinds.most_common():
        print(f"\n== {k}: {n} words ({n / len(pairs):.1%})")
        for example in examples[k][:args.show]:
            print("  ", example)


if __name__ == "__main__":
    main()
