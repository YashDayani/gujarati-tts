"""Gujarati phoneme inventory for tiny-voca.

The first 17 symbols (specials and punctuation) are identical to tiny-voca's,
so its code that looks for BOS, EOS, word spaces and pause-carrying marks works
unchanged. The phones that follow are Gujarati.

APPEND-ONLY: changing the order or removing a symbol invalidates every
annotation and checkpoint made with it.
"""


PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION = (",", ".", "?", "!", ";", ":", '"', "'", "(", ")", "—", "…")

CONSONANTS = (
    "k", "kʰ", "ɡ", "ɡʱ", "ŋ",            # ક ખ ગ ઘ ઙ
    "tʃ", "tʃʰ", "dʒ", "dʒʱ", "ɲ",        # ચ છ જ ઝ ઞ
    "ʈ", "ʈʰ", "ɖ", "ɖʱ", "ɳ",            # ટ ઠ ડ ઢ ણ
    "t̪", "t̪ʰ", "d̪", "d̪ʱ", "n",          # ત થ દ ધ ન
    "p", "pʰ", "b", "bʱ", "m",            # પ (ફ) બ ભ મ
    "j", "r", "l", "ɭ", "ʋ",              # ય ર લ ળ વ
    "ʃ", "s", "ɦ",                        # શ/ષ સ હ
    "f", "z", "ɽ",                        # ફ, જ઼, ડ઼
)
ORAL_VOWELS = ("ə", "a", "i", "u", "e", "o", "ɛ", "ɔ")
NASAL_VOWELS = ("ə̃", "ã", "ĩ", "ũ", "ẽ", "õ", "ɛ̃", "ɔ̃")
VOWELS = ORAL_VOWELS + NASAL_VOWELS
PHONES = CONSONANTS + VOWELS
SYMBOLS = SPECIALS + PUNCTUATION + PHONES

NASALIZE = dict(zip(ORAL_VOWELS, NASAL_VOWELS))
VOICELESS = frozenset(("k", "kʰ", "tʃ", "tʃʰ", "ʈ", "ʈʰ", "t̪", "t̪ʰ", "p", "pʰ", "f", "ʃ", "s"))

# Label of the forced aligner (facebook/wav2vec2-lv-60-espeak-cv-ft) used for
# each Gujarati phone. Used ONLY to time the training audio; the TTS model
# never sees these labels and keeps every distinction of PHONES.
#
# The recogniser was not trained on Gujarati. Measured on Gujarati speech, it
# almost never emits its rare labels (aspirated stops, dental t̪, ʋ, nasal
# vowels, ə): their mean probability over the aligned frames was below 0.01,
# and what it heard there was the plain sound (t for t̪ and t̪ʰ, v for ʋ, a for
# ə, u for ũ). Aligning to the label it actually uses gives confident spans.
ALIGNER_LABELS = {
    "kʰ": "k", "ɡʱ": "ɡ", "tʃʰ": "tʃ", "dʒʱ": "dʒ",
    "ʈ": "t", "ʈʰ": "t", "ɖ": "d", "ɖʱ": "d", "ɳ": "n", "ɽ": "ɾ",
    "t̪": "t", "t̪ʰ": "t", "d̪": "d", "d̪ʱ": "d",
    "pʰ": "p", "bʱ": "b", "ʋ": "v", "ɭ": "l", "ɦ": "h",
    "ə": "a", "ə̃": "a", "ã": "a", "ĩ": "i", "ũ": "u", "ẽ": "e", "õ": "o", "ɛ̃": "ɛ", "ɔ̃": "ɔ",
}
