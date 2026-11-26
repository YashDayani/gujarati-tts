"""Pronunciation fixes: words the rules (or the voice generator) get wrong.

Each line of ``data/pronunciations.tsv`` (and of the file named by the
GUJARATI_LEXICON environment variable, if set) is

    word <TAB> how to say it <TAB> optional note

"How to say it" is either a Gujarati respelling (કૃષ્ણ -> ક્રિશ્ના) or, between
slashes, the exact phones separated by spaces (/k r i ʃ n a/). A respelling is
used twice, which keeps the training audio and the model's phonemes in step:

  * the voice generator reads the respelled text (``respell``), so the training
    audio says the word the right way;
  * the phonemizer turns the respelling into phones (``lookup``), so the tiny
    model learns those phones for the original spelling.

A word also matches with a common ending attached: an entry for ગુજરાત fixes
ગુજરાતમાં, ગુજરાતનો and so on.
"""

import os
from pathlib import Path
import unicodedata

DEFAULT = Path(__file__).parent / "data" / "pronunciations.tsv"
# Postpositions and endings written joined to the word, longest first.
SUFFIXES = ("માંથી", "માં", "થી", "નાં", "નો", "ની", "નું", "ના", "ને", "એ", "ઓ", "પર", "ના")
SUFFIXES = tuple(sorted(set(SUFFIXES), key=len, reverse=True))


def _paths():
    paths = [DEFAULT]
    if os.environ.get("GUJARATI_LEXICON"):
        paths.append(Path(os.environ["GUJARATI_LEXICON"]))
    return paths


def load():
    entries = {}
    for path in _paths():
        if not path.exists():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 2 or not fields[0].strip() or not fields[1].strip():
                raise ValueError(f"{path}:{number}: expected 'word<TAB>pronunciation'")
            word = unicodedata.normalize("NFC", fields[0].strip())
            entries[word] = unicodedata.normalize("NFC", fields[1].strip())
    return entries


ENTRIES = load()


def _split(word):
    """``(entry key, ending)`` for a word in the list, else ``None``."""
    if word in ENTRIES:
        return word, ""
    for suffix in SUFFIXES:
        if word.endswith(suffix) and word[:-len(suffix)] in ENTRIES:
            return word[:-len(suffix)], suffix
    return None


def lookup(word, phones_of):
    """Phones for ``word`` from the list, or ``None``. ``phones_of`` converts a
    respelling (and an ending) by the normal rules."""
    found = _split(word)
    if found is None:
        return None
    key, suffix = found
    value = ENTRIES[key]
    if value.startswith("/") and value.endswith("/"):
        return value[1:-1].split() + (phones_of(suffix) if suffix else [])
    return phones_of(value + suffix)


def respell(text):
    """``text`` with listed words replaced by their respellings, for the voice
    generator. Phone-only entries (/.../) cannot be given to it and stay as written."""
    from .phonemizer import expand_abbreviations
    out = []
    for token in expand_abbreviations(text).split(" "):
        core = token.strip("\"'(),.?!;:—…")
        found = _split(core) if core else None
        if found and not ENTRIES[found[0]].startswith("/"):
            token = token.replace(core, ENTRIES[found[0]] + found[1], 1)
        out.append(token)
    return " ".join(out)


def fingerprint_payload():
    return dict(sorted(ENTRIES.items()))
