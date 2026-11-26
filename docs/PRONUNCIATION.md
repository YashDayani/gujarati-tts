# Pronunciation

The model is told *what sounds to make* by a rule-based Gujarati phonemizer
([`src/gujarati_voca/phonemizer.py`](../src/gujarati_voca/phonemizer.py)).
When a word sounds wrong, the cause is almost always one of these:

1. **The rules give the wrong sounds.** Most often the silent inherent vowel is in the wrong place, which is common in compounds, loanwords and names. Fix it with the word list below.
2. **The training audio said it wrongly**, and the model learned that. The word check catches most of these, but not all. Fix it with the word list, then regenerate and retrain.

## See what the model is asked to say

```bash
pip install -e .
python -c "from gujarati_voca import ipa; print(ipa('સંભવિત'))"
```

The demo shows the same under **"Sounds the model read"**. Each symbol is one sound. For example:

- `ə` is the short inherent *a* (as in *about*); `a` is ા.
- `t̪ d̪` are dental (ત દ); `ʈ ɖ` are retroflex (ટ ડ).
- `ʰ` marks aspiration, `ʱ` marks breathy voice (ઘ ધ ભ), and `~` above a vowel marks nasalisation.

All 69 symbols are listed in [`symbols.py`](../src/gujarati_voca/symbols.py).

## Fix a word: the pronunciation list

Edit [`src/gujarati_voca/data/pronunciations.tsv`](../src/gujarati_voca/data/pronunciations.tsv). Each line is a word, a **tab**, how to say it, and optionally a tab and a note.
"How to say it" is one of two things:

- **A Gujarati respelling**, written the way it sounds, using ્ (virama) to remove a vowel. This is the easiest option, and the voice generator understands it too. The format is:
  ```
  word	respelling	optional note
  ```
- **Exact sounds** between slashes, for full control. For example, the rules read સંભવિત as `səmbʱʋit̪`, dropping the vowel after ભ. This entry keeps it:
  ```
  સંભવિત	/s ə m bʱ ə ʋ i t̪/	keep the vowel after ભ
  ```

Endings are handled automatically: an entry for ગુજરાત also fixes ગુજરાતમાં, ગુજરાતનો, and so on.
To keep a list outside the repository, set `GUJARATI_LEXICON=/path/to/my-list.tsv`.
It is read in addition to the built-in list.

### When does a fix take effect?

- **The demo, immediately.** Restart it. It notices that the list changed since training and loads anyway (it prints a note). The model knows every Gujarati sound, so a respelled word usually comes out right without retraining.
- **The model's own habits, after retraining.** If the training audio said a word wrongly many times, the model may still drift toward that. Regenerate the audio for sentences containing the word and train again.

Adding to the list changes the front end's fingerprint, which is stored in the model. `tiny_voca.infer` therefore refuses to load an older model unless you pass `--allow-frontend-mismatch`.

## Known weak spots

These words were flagged during checking: **સંભવિત, મદદરૂપ, નાપસંદ, હિમાંશુ, પર્યટન, વિશ્વાસપાત્ર**.
A native speaker deciding the right respelling for each, and adding it to the list, is the most useful contribution to this project.

- **Numbers:** [`numbers.py`](../src/gujarati_voca/numbers.py) spells 1–99 from reference lists. A native speaker should read through them once.
- **Conventions:** ફ is read *f* and ષ is read *ʃ*, as most speakers do today. Change them in `phonemizer.py` if your dialect differs.
- **English words** in Gujarati script are read by Gujarati rules. English in Latin letters is spelled out letter by letter.

## Changing the rules themselves

The rules live in `phonemizer.py` (`delete_schwas`, `adjust`, and the anusvara handling in `rule_phones`), and they are covered by [`tests/test_phonemizer.py`](../tests/test_phonemizer.py).

Before changing a rule, check it against many words, not one. `tools/audit_wiktionary.py` compares the rules with Wiktionary's Gujarati pronunciations.
In this project three tempting rule changes were reverted because they made other words worse.

After a rule change, bump `VERSION` in `phonemizer.py`, run the tests, and retrain: the model must hear the new sounds in its training data.
