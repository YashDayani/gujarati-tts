"""Gujarati text -> phonemes, by rule. No dictionary, no neural model.

Gujarati spelling is close to its pronunciation. What the script does not show,
and what these rules supply:

* Inherent vowel deletion. Every consonant letter carries a short "a" (ə)
  unless a vowel sign or a virama replaces it, but speakers drop it at the end
  of a word (કમલ -> kəməl) and between a vowel-consonant and a consonant-vowel
  inside it (ગુજરાતી -> ɡudʒrat̪i, સરકાર -> sərkar). Scanned right to left so a
  deletion blocks the one before it (સમજણ -> səmdʒəɳ, not səmdʒɳ).
* Anusvara ( ં ). Before a stop or a nasal it is a nasal consonant at the same
  place (સંબંધ -> səmbənd̪ʱ); elsewhere it nasalizes the vowel (છું -> tʃʰũ).
* Length. ઇ/ઈ and ઉ/ઊ are written differently but sound the same in Gujarati.
* ફ is read f, ષ is read ʃ, જ્ઞ is read ɡn, as most speakers say them today.

Gujarati has no lexical stress, so every stress value is 0.
"""

from dataclasses import dataclass, field
import hashlib
import json
import re
import unicodedata

from . import lexicon
from .numbers import expand_numbers
from .symbols import NASALIZE, PHONES, PUNCTUATION, SYMBOLS, VOWELS

VERSION = 2

CONSONANTS = {
    "ક": "k", "ખ": "kʰ", "ગ": "ɡ", "ઘ": "ɡʱ", "ઙ": "ŋ",
    "ચ": "tʃ", "છ": "tʃʰ", "જ": "dʒ", "ઝ": "dʒʱ", "ઞ": "ɲ",
    "ટ": "ʈ", "ઠ": "ʈʰ", "ડ": "ɖ", "ઢ": "ɖʱ", "ણ": "ɳ",
    "ત": "t̪", "થ": "t̪ʰ", "દ": "d̪", "ધ": "d̪ʱ", "ન": "n",
    "પ": "p", "ફ": "f", "બ": "b", "ભ": "bʱ", "મ": "m",
    "ય": "j", "ર": "r", "લ": "l", "ળ": "ɭ", "વ": "ʋ",
    "શ": "ʃ", "ષ": "ʃ", "સ": "s", "હ": "ɦ",
}
NUKTA_CONSONANTS = {"જ": "z", "ફ": "f", "ડ": "ɽ", "ઢ": "ɽ", "ક": "k", "ખ": "kʰ", "ગ": "ɡ"}
INDEPENDENT_VOWELS = {
    "અ": ("ə",), "આ": ("a",), "ઇ": ("i",), "ઈ": ("i",), "ઉ": ("u",), "ઊ": ("u",),
    "ઋ": ("r", "u"), "ૠ": ("r", "u"), "ઌ": ("l", "u"), "ઍ": ("ɛ",), "એ": ("e",),
    "ઐ": ("ə", "i"), "ઑ": ("ɔ",), "ઓ": ("o",), "ઔ": ("ə", "u"),
}
VOWEL_SIGNS = {
    "ા": ("a",), "િ": ("i",), "ી": ("i",), "ુ": ("u",), "ૂ": ("u",),
    "ૃ": ("r", "u"), "ૄ": ("r", "u"), "ૅ": ("ɛ",), "ે": ("e",), "ૈ": ("ə", "i"),
    "ૉ": ("ɔ",), "ો": ("o",), "ૌ": ("ə", "u"),
}
VIRAMA, NUKTA, ANUSVARA, CANDRABINDU, VISARGA, AVAGRAHA = "્", "઼", "ં", "ઁ", "ઃ", "ઽ"
OM = "ૐ"
JOINERS = "‌‍"

VELARS = {"k", "kʰ", "ɡ", "ɡʱ"}
OPEN = {"e": "ɛ", "o": "ɔ", "ẽ": "ɛ̃", "õ": "ɔ̃"}
HOMORGANIC = {}
for _nasal, _group in (("ŋ", "k kʰ ɡ ɡʱ ŋ"), ("ɲ", "tʃ tʃʰ dʒ dʒʱ ɲ"), ("ɳ", "ʈ ʈʰ ɖ ɖʱ ɳ ɽ"),
                       ("n", "t̪ t̪ʰ d̪ d̪ʱ n"), ("m", "p pʰ b bʱ m f")):
    HOMORGANIC.update(dict.fromkeys(_group.split(), _nasal))

# Latin letters are spelled out by their names, as Gujarati speakers say them.
LETTER_NAMES = {
    "a": "એ", "b": "બી", "c": "સી", "d": "ડી", "e": "ઈ", "f": "એફ", "g": "જી", "h": "એચ",
    "i": "આઈ", "j": "જે", "k": "કે", "l": "એલ", "m": "એમ", "n": "એન", "o": "ઓ", "p": "પી",
    "q": "ક્યૂ", "r": "આર", "s": "એસ", "t": "ટી", "u": "યૂ", "v": "વી", "w": "ડબલ્યૂ",
    "x": "એક્સ", "y": "વાય", "z": "ઝેડ",
}

_QUOTES = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "`": "'", "´": "'",
                         "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
                         "–": "—", "―": "—", "[": "(", "{": "(", "]": ")", "}": ")",
                         "।": ".", "॥": "."})
_PUNCTUATION = frozenset(PUNCTUATION)


class NothingToPronounce(ValueError):
    """The text has no Gujarati letter, number or Latin letter to say."""


@dataclass
class Akshara:
    """One written syllable: a consonant cluster and the vowel after it."""
    consonants: list = field(default_factory=list)
    vowel: tuple = ("ə",)          # () when a virama removed it or the rules deleted it
    inherent: bool = True          # vowel is the unwritten ə, which the rules may delete
    nasal: str = ""                # "anusvara" or "candrabindu"
    visarga: bool = False
    open: bool = False             # ended with a virama: the next consonant joins the cluster


ABBREVIATIONS = {"દા.ત.": "દાખલા તરીકે", "દા. ત.": "દાખલા તરીકે", "કિ.મી.": "કિલોમીટર", "કિમી.": "કિલોમીટર",
                 "સે.મી.": "સેન્ટિમીટર", "ડૉ.": "ડૉક્ટર", "ડો.": "ડૉક્ટર", "પ્રો.": "પ્રોફેસર", "ઈ.સ.": "ઈસવીસન",
                 "નં.": "નંબર", "રૂ.": "રૂપિયા", "વગેરે.": "વગેરે."}


def expand_abbreviations(text):
    for short, full in ABBREVIATIONS.items():
        text = text.replace(short, full)
    return text


def normalize(text):
    text = unicodedata.normalize("NFC", text).translate(_QUOTES)
    text = expand_abbreviations(text)
    text = text.replace(OM, "ઓમ")
    text = re.sub(r"\.{3,}", "…", text)
    text = re.sub(r"-{2,}|\s-\s", "—", text)
    text = re.sub(r"(?<=\w)-(?=\w)", " ", text)
    text = expand_numbers(text)
    text = re.sub(r"[A-Za-z]+", lambda m: " ".join(LETTER_NAMES[c] for c in m.group().lower()), text)
    return re.sub(r"\s+", " ", text).strip()


def syllables(word):
    """Split one Gujarati word into aksharas. Unknown characters are skipped."""
    units = []
    chars = [c for c in word if c not in JOINERS]
    i = 0
    while i < len(chars):
        char = chars[i]
        if char in CONSONANTS:
            phone = CONSONANTS[char]
            if i + 1 < len(chars) and chars[i + 1] == NUKTA:
                phone = NUKTA_CONSONANTS.get(char, phone)
                i += 1
            if units and units[-1].open:
                units[-1].consonants.append(phone)
                units[-1].vowel, units[-1].inherent, units[-1].open = ("ə",), True, False
            else:
                units.append(Akshara([phone]))
        elif char in VOWEL_SIGNS and units and units[-1].consonants and not units[-1].open:
            units[-1].vowel, units[-1].inherent = VOWEL_SIGNS[char], False
        elif char in INDEPENDENT_VOWELS:
            units.append(Akshara([], INDEPENDENT_VOWELS[char], False))
        elif char == VIRAMA and units and units[-1].consonants:
            units[-1].vowel, units[-1].inherent, units[-1].open = (), False, True
        elif char in (ANUSVARA, CANDRABINDU) and units:
            units[-1].nasal = "anusvara" if char == ANUSVARA else "candrabindu"
            units[-1].open = False
        elif char == VISARGA and units:
            units[-1].visarga = True
        i += 1
    for unit in units:
        unit.open = False
        if unit.consonants[-2:] == ["dʒ", "ɲ"]:                     # જ્ઞ is said ɡn
            unit.consonants[-2:] = ["ɡ", "n"]
    return units


def deletable(unit):
    return unit.inherent and not unit.nasal and not unit.visarga and len(unit.consonants) == 1


def final_deletable(unit):
    """A word-final ə goes after one consonant, and after a cluster too unless
    it ends in r, j or ʋ, which need a vowel to be heard (પત્ર, વાક્ય, મહત્વ;
    but ધર્મ -> d̪ʱərm, દોસ્ત -> d̪ost̪)."""
    if not (unit.inherent and not unit.nasal and not unit.visarga and unit.consonants):
        return False
    return len(unit.consonants) == 1 or unit.consonants[-1] not in ("r", "j", "ʋ")


def delete_schwas(units):
    if len(units) > 1 and final_deletable(units[-1]):
        units[-1].vowel = ()
    for i in range(len(units) - 2, 0, -1):
        before, unit, after = units[i - 1], units[i], units[i + 1]
        if (deletable(unit) and before.vowel and after.vowel
                and len(after.consonants) == 1):
            unit.vowel = ()
    return units


def word_phones(word):
    listed = lexicon.lookup(word, rule_phones)
    return listed if listed is not None else rule_phones(word)


def rule_phones(word):
    units = delete_schwas(syllables(word))
    phones = []
    for index, unit in enumerate(units):
        phones += unit.consonants
        vowel = list(unit.vowel)
        if unit.nasal and vowel:
            following = units[index + 1].consonants[:1] if index + 1 < len(units) else []
            after_schwa = vowel[-1] == "ə"
            if unit.nasal == "anusvara" and following and after_schwa:
                # after ə: a nasal consonant, at the place of a following stop
                # (સંબંધ -> səmbənd̪ʱ), else n (હંસ -> həns, સંસ્કૃતિ -> sənskrut̪i)
                vowel.append(HOMORGANIC.get(following[0], "n"))
            elif unit.nasal == "anusvara" and following and following[0] in HOMORGANIC:
                vowel.append(HOMORGANIC[following[0]])              # લાંબું -> lambũ, સિંદૂર -> sind̪ur
            else:                                                   # છું -> tʃʰũ, નહીં -> nəɦĩ
                last = max(i for i, p in enumerate(vowel) if p in NASALIZE)
                vowel[last] = NASALIZE[vowel[last]]
        elif unit.nasal:
            vowel.append("n")
        phones += vowel
        if unit.visarga:
            phones.append("ɦ")
    return adjust(phones)


FLAP, OPEN_AFTER_H = True, True


def adjust(phones):
    """Sound changes across akshara boundaries."""
    phones = list(phones)
    for i, phone in enumerate(phones):
        before = phones[i - 1] if i else None
        after = phones[i + 1] if i + 1 < len(phones) else None
        # ડ/ઢ after a vowel and before a vowel or the end of the word is a flap:
        # ઘોડો -> ɡʱoɽo, બિલાડી -> bilaɽi, છોડ -> tʃʰoɽ
        if FLAP and phone in ("ɖ", "ɖʱ") and before in VOWELS and (after is None or after in VOWELS):
            phones[i] = "ɽ"
        # ə + h + e/o opens the vowel: શહેર -> ʃəɦɛr, કહેવું -> kəɦɛʋũ, પહોંચ -> pəɦɔ̃tʃ
        if OPEN_AFTER_H and phone in OPEN and before == "ɦ" and i >= 2 and phones[i - 2] in ("ə", "ə̃"):
            phones[i] = OPEN[phone]
    return phones


def chunks(text):
    """``(is_punctuation, piece)`` for normalized text."""
    start = 0
    for i, char in enumerate(text):
        if char in _PUNCTUATION:
            if text[start:i].strip():
                yield False, text[start:i].strip()
            yield True, char
            start = i + 1
    if text[start:].strip():
        yield False, text[start:].strip()


def pieces(text):
    """What tiny-voca's ``tokenize`` takes: ``(True, mark)`` for punctuation and
    ``(False, words)`` for text, each word a list of ``(phone, stress)``."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    result = []
    for punctuation, piece in chunks(normalize(text)):
        if punctuation:
            result.append((True, piece))
            continue
        words = [[(p, 0) for p in word_phones(w)] for w in piece.split()]
        words = [w for w in words if w]
        if words:
            result.append((False, words))
    if not any(not punctuation for punctuation, _ in result):
        raise NothingToPronounce("the text has nothing to pronounce")
    return result


def ipa(text):
    """Readable phonemes, words separated by spaces: for checking by ear and eye."""
    out = []
    for punctuation, value in pieces(text):
        out.append(value if punctuation else " ".join("".join(p for p, _ in w) for w in value))
    return " ".join(out)


def identity():
    payload = {"name": "gujarati_voca", "version": VERSION, "symbols": list(SYMBOLS),
               "consonants": CONSONANTS, "nukta": NUKTA_CONSONANTS,
               "independent": {k: list(v) for k, v in INDEPENDENT_VOWELS.items()},
               "signs": {k: list(v) for k, v in VOWEL_SIGNS.items()},
               "lexicon": lexicon.fingerprint_payload()}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    return {"name": "gujarati_voca", "version": VERSION, "fingerprint": hashlib.sha256(blob).hexdigest()}


assert all(p in PHONES for p in list(CONSONANTS.values()) + list(NUKTA_CONSONANTS.values()) + list(HOMORGANIC.values()))
assert all(p in PHONES for v in list(INDEPENDENT_VOWELS.values()) + list(VOWEL_SIGNS.values()) for p in v)
assert set(NASALIZE.values()) <= set(VOWELS)
