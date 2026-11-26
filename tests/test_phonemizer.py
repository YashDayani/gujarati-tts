import json
from pathlib import Path

import pytest

from gujarati_voca import ALIGNER_LABELS, PHONES, SYMBOLS, NothingToPronounce, ipa, pieces
from gujarati_voca.numbers import integer_words, number_words

TINY_VOCA_PREFIX = ("<pad>", "<bos>", "<eos>", "<sp>", "<unk>",
                    ",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")


@pytest.mark.parametrize("word, expected", [
    ("ગુજરાતી", "ɡudʒrat̪i"),          # medial schwa deleted
    ("કમલ", "kəməl"),                 # final deleted, medial kept before it
    ("સમજણ", "səmdʒəɳ"),              # right-to-left: one deletion blocks the next
    ("સરકાર", "sərkar"),
    ("અમદાવાદ", "əmd̪aʋad̪"),
    ("નમસ્તે", "nəməst̪e"),            # no deletion before a cluster
    ("છું", "tʃʰũ"),                   # anusvara at the end nasalizes
    ("સંબંધ", "səmbənd̪ʱ"),            # anusvara before a stop is a homorganic nasal
    ("પંખો", "pəŋkʰo"),
    ("નહીં", "nəɦĩ"),
    ("જ્ઞાન", "ɡnan"),
    ("ક્ષમા", "kʃəma"),
    ("ફૂલ", "ful"),
    ("ધર્મ", "d̪ʱərm"),                 # final cluster drops ə
    ("પત્ર", "pət̪rə"),                 # ... unless it ends in r, j or ʋ
    ("ન", "nə"),                      # one-syllable word keeps ə
])
def test_words(word, expected):
    assert ipa(word) == expected


def test_sentence_marks_and_danda():
    assert ipa("મારું નામ યશ છે। તમે કેમ છો?") == "marũ nam jəʃ tʃʰe . t̪əme kem tʃʰo ?"


def test_numbers():
    assert integer_words(25) == "પચ્ચીસ"
    assert integer_words(120000) == "એક લાખ વીસ હજાર"
    assert integer_words(305) == "ત્રણ સો પાંચ"
    assert number_words("૧૨") == "બાર"
    assert number_words("3.5") == "ત્રણ પોઈન્ટ પાંચ"


def test_latin_is_spelled():
    assert ipa("AI") == "e ai"


def test_nothing_to_pronounce():
    with pytest.raises(NothingToPronounce):
        pieces("... !")


def test_inventory_matches_tiny_voca_layout():
    assert SYMBOLS[:17] == TINY_VOCA_PREFIX
    assert len(set(SYMBOLS)) == len(SYMBOLS)


def test_every_phone_has_an_aligner_label():
    vocabulary = json.loads((Path(__file__).parent / "aligner_vocab.json").read_text(encoding="utf-8"))
    missing = [p for p in PHONES if ALIGNER_LABELS.get(p, p) not in vocabulary]
    assert not missing


def test_all_output_phones_are_in_inventory():
    text = "આ વાક્યમાં ઋષિ, ઍપલ, ઑફિસ, દુઃખ, ઔષધ, ઐરાવત, ખ઼ુશી અને ઝ઼ીરો જેવા શબ્દો છે."
    for punctuation, value in pieces(text):
        if not punctuation:
            assert all(p in PHONES for word in value for p, _ in word)


def test_pronunciation_list(monkeypatch):
    from gujarati_voca import lexicon
    monkeypatch.setattr(lexicon, "ENTRIES", {"કૃષ્ણ": "ક્રિશ્ના", "ગુજરાત": "/ɡ u dʒ ə r a t̪/"})
    assert ipa("કૃષ્ણ") == "kriʃna"
    assert ipa("કૃષ્ણની") == "kriʃnani"                       # ending kept
    assert ipa("ગુજરાતમાં") == "ɡudʒərat̪mã"                   # phone entry + ending
    assert lexicon.respell("કૃષ્ણ આવ્યા.") == "ક્રિશ્ના આવ્યા."
    assert lexicon.respell("ગુજરાતમાં") == "ગુજરાતમાં"         # phone-only entries are not respelled


@pytest.mark.parametrize("word, expected", [
    ("ઘોડો", "ɡʱoɽo"),          # ડ between vowels is a flap
    ("બિલાડી", "bilaɽi"),
    ("ડોક્ટર", "ɖokʈər"),        # word-initial ડ stays
    ("શહેર", "ʃəɦɛr"),          # ə + h + e opens to ɛ
    ("કહેવું", "kəɦɛʋũ"),
    ("હંસ", "ɦəns"),            # anusvara after ə before a fricative is n
])
def test_rule_refinements(word, expected):
    assert ipa(word) == expected
