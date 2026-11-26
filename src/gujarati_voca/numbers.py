"""Numbers to Gujarati words (Indian grouping: hundred, thousand, lakh, crore).

Gujarati has an irregular word for every number from 1 to 99. The table below
was written from reference lists, not checked by a native speaker yet: have
someone read through UNITS before relying on spoken numbers.
"""

import re

UNITS = (
    "શૂન્ય", "એક", "બે", "ત્રણ", "ચાર", "પાંચ", "છ", "સાત", "આઠ", "નવ",
    "દસ", "અગિયાર", "બાર", "તેર", "ચૌદ", "પંદર", "સોળ", "સત્તર", "અઢાર", "ઓગણીસ",
    "વીસ", "એકવીસ", "બાવીસ", "ત્રેવીસ", "ચોવીસ", "પચ્ચીસ", "છવ્વીસ", "સત્તાવીસ", "અઠ્ઠાવીસ", "ઓગણત્રીસ",
    "ત્રીસ", "એકત્રીસ", "બત્રીસ", "તેત્રીસ", "ચોત્રીસ", "પાંત્રીસ", "છત્રીસ", "સાડત્રીસ", "આડત્રીસ", "ઓગણચાલીસ",
    "ચાલીસ", "એકતાલીસ", "બેતાલીસ", "ત્રેતાલીસ", "ચુંમાલીસ", "પિસ્તાલીસ", "છેતાલીસ", "સુડતાલીસ", "અડતાલીસ", "ઓગણપચાસ",
    "પચાસ", "એકાવન", "બાવન", "ત્રેપન", "ચોપન", "પંચાવન", "છપ્પન", "સત્તાવન", "અઠ્ઠાવન", "ઓગણસાઠ",
    "સાઠ", "એકસઠ", "બાસઠ", "ત્રેસઠ", "ચોસઠ", "પાંસઠ", "છાસઠ", "સડસઠ", "અડસઠ", "ઓગણસિત્તેર",
    "સિત્તેર", "એકોતેર", "બોતેર", "તોંતેર", "ચુમોતેર", "પંચોતેર", "છોતેર", "સિત્યોતેર", "ઇઠ્યોતેર", "ઓગણાએંસી",
    "એંસી", "એક્યાસી", "બ્યાસી", "ત્યાસી", "ચોર્યાસી", "પંચાસી", "છ્યાસી", "સિત્યાસી", "ઈઠ્યાસી", "નેવ્યાસી",
    "નેવું", "એકાણું", "બાણું", "ત્રાણું", "ચોરાણું", "પંચાણું", "છન્નું", "સત્તાણું", "અઠ્ઠાણું", "નવ્વાણું",
)
assert len(UNITS) == 100

SCALES = ((10_000_000, "કરોડ"), (100_000, "લાખ"), (1_000, "હજાર"), (100, "સો"))
GUJARATI_DIGITS = str.maketrans("૦૧૨૩૪૫૬૭૮૯", "0123456789")
POINT = "પોઈન્ટ"
PERCENT = "ટકા"


def integer_words(value):
    if value < 0:
        return "માઈનસ " + integer_words(-value)
    if value < 100:
        return UNITS[value]
    words = []
    for size, name in SCALES:
        if value >= size:
            count, value = divmod(value, size)
            words.append(f"{integer_words(count)} {name}")
    if value:
        words.append(UNITS[value])
    return " ".join(words)


def number_words(token):
    """``"12"``, ``"3.5"``, ``"1,20,000"`` -> words. Digits after a decimal
    point are read one at a time."""
    token = token.translate(GUJARATI_DIGITS).replace(",", "")
    whole, _, fraction = token.partition(".")
    words = integer_words(int(whole)) if whole else UNITS[0]
    if fraction:
        words += f" {POINT} " + " ".join(UNITS[int(d)] for d in fraction)
    return words


_NUMBER = re.compile(r"[0-9૦-૯]+(?:[,][0-9૦-૯]{2,3})*(?:\.[0-9૦-૯]+)?")


def expand_numbers(text):
    text = re.sub(r"([0-9૦-૯])\s*%", r"\1 " + PERCENT, text)
    return _NUMBER.sub(lambda match: f" {number_words(match.group())} ", text)
