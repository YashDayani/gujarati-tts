# How it works

This page explains each stage of the pipeline: what it does, why, and which file does it.
For running it, see [TRAINING.md](TRAINING.md).

## The idea

A good text-to-speech model normally needs many hours of studio recordings of one speaker.
This project avoids that:

1. A **large, slow** voice-cloning model (the *teacher*) imitates the voice from a few seconds of reference audio. It reads a few thousand Gujarati sentences in that voice.
2. A **small, fast** model (the *student*, tiny-voca) learns from that synthetic speech.

The student has about 70 times fewer parameters than the teacher (4.5M vs ~336M) and is fast enough for a phone or browser.

```mermaid
flowchart TD
  R[voice/: 8 reference clips + transcripts] --> G
  C[corpus/sentences.jsonl: 8,324 sentences] --> G
  G[1. generate_indicf5.py<br/>teacher speech] --> K[2. pronunciation_check.py<br/>word-by-word check]
  K -- misheard --> G
  K -- accepted --> P[3. package_parquet.py<br/>trim, level, pack]
  P --> F[4a. tiny_voca.prepare<br/>pitch + features]
  F --> A[4b. tiny_voca.annotate<br/>phoneme alignment]
  E[English tiny-voca.pt] --> X[convert_english_checkpoint.py]
  X --> T
  A --> T[5. tiny_voca.train<br/>fine-tune]
  T --> O[6. samples + ONNX export]
```

## 0. The sentences (`corpus/`, `scripts/build_corpus.py`)

The training text is a list of 8,324 Gujarati sentences:

- **Sources:** Gujarati Wikipedia (CC BY-SA) and the verified part of AI4Bharat's [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) corpus (CC BY 4.0). Together they were about 5 million sentences.
- **Cleaning:** removes broken encodings, fragments that start mid-sentence, abbreviations, decimals and sentences made of rare words. Every word must appear at least 40 times in the pool.
- **Coverage:** sentences are picked greedily so that every pair of neighbouring sounds appears. The final list covers 1,383 of the 1,385 sound pairs seen. Rare sounds (ઙ, ઞ, ળ, ઋ, ...) got an extra boost (`tools/boost_rare_sounds.py`).
- **Conversation:** 1,200 everyday conversational sentences are spread through the list (`tools/add_conversational.py`). Without them the model sounds like it is reading an encyclopedia.
- **Splits:** 80 validation and 80 test sentences are held out. The split is decided by a hash of the sentence id.

The pipeline only generates as much as it needs (`HOURS`, default 2 hours of audio), in list order. The conversational sentences are spread so that any prefix of the list contains some.

## 1. Teacher speech (`scripts/generate_indicf5.py`)

[IndicF5](https://huggingface.co/ai4bharat/IndicF5) (AI4Bharat, MIT) is a flow-matching voice-cloning model for Indian languages. It is given a reference clip, that clip's exact transcript, and the new text. It then speaks the new text in the reference voice and manner.

- **Styles:** the voice has four kinds of reference clips: neutral, happy, serious and question. Each sentence is assigned a style, and the style decides which voice label the clip is trained under:
  - sentences ending in `?` use the *question* clip but are filed as `NEUTRAL`;
  - sentences ending in `!` use the *happy* clip;
  - the rest are spread over the three styles.
- **Two takes per style:** the take is chosen by a hash of the sentence id, so the teacher does not copy one recording's quirks.
- **Settings:**
  - 16 flow steps, twice as fast as the default 32 with no audible loss;
  - fp32 (fp16 produces NaNs);
  - the CUDA, Apple MPS and CPU backends all work.
- The text is passed through the same pronunciation list as the student (`respell`), so a fixed word is fixed in the training audio too.

Everything is journalled in `generated.jsonl`. An interrupted run continues where it stopped.

## 2. Word-by-word check (`scripts/pronunciation_check.py`)

The teacher sometimes skips, repeats or mangles a word. Every clip is transcribed with [IndicConformer-600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) (RNN-T head, run through ONNX), and the transcript is aligned word by word with the text.

- **Normalisation:** before comparing, spellings that sound the same are merged: nasal marks, ૃ and ્ર, ષ and શ, ત્ત્વ, ધ્ધ, and digits turned back into words. Words the recogniser splits or joins are re-paired.
- **Verdicts:** a clip with any misheard word is *rejected* and generated again with a different take.
  - From the second attempt on, one misheard word is allowed, because the recogniser is sometimes the one that is wrong.
  - After two redo rounds, clips that still fail are dropped.
- **Review:** `review.html` lists every clip with misheard words highlighted, so you can listen and judge.

In the published run the check accepted 80% of clips the first time and 96% after two rounds.

(`scripts/filter_asr.py` is an older, coarser check by character error rate with Meta's MMS model. It is kept for reference and is not used by the pipeline.)

## 3. Packing (`scripts/package_parquet.py`)

Accepted clips are trimmed (silence at the ends), levelled to the same loudness, and stored as FLAC inside Parquet files with their text, voice and split. This is the format tiny-voca reads, and it is what [`dataset/`](../dataset/) contains.

## 4. From text to sounds, and timing them

### The phonemizer (`src/gujarati_voca/`)

Gujarati spelling is close to pronunciation, with a few systematic exceptions. The rules:

- **The inherent vowel (schwa) is often silent.** કમલ is *kəməl*, not *kəmələ*. Schwas are deleted right to left wherever deleting leaves a pronounceable vowel-consonant-consonant-vowel pattern. A final schwa stays after clusters ending in r, j or ʋ, as in મિત્ર.
- **Anusvara (ં)** becomes the nasal of the following consonant: ŋ before k-sounds, m before p-sounds, and so on. After ə before a non-stop it becomes n. At the end of a word it nasalises the vowel.
- **Flap:** ડ and ઢ between vowels are flapped (ɽ).
- **Murmured vowels:** ə + હ + e/o becomes ɛ/ɔ, as in કહે.
- **Conventions:** ફ is read *f*, ષ is read *ʃ*, and જ્ઞ is read *ɡn*, as most speakers do today.
- **Numbers** are read in Indian grouping (લાખ, કરોડ) with Gujarati number words. Common abbreviations are expanded. Latin letters are spelled out.

The output uses 69 symbols (`symbols.py`): 17 specials and punctuation (the same as English tiny-voca), 36 consonants, 8 oral and 8 nasal vowels. Try it:

```bash
python -c "from gujarati_voca import ipa; print(ipa('ગુજરાત ભારતના પશ્ચિમ કિનારે આવેલું છે.'))"
```

Words the rules get wrong are fixed in a list: see [PRONUNCIATION.md](PRONUNCIATION.md).

### Features and alignment (`tiny_voca.prepare`, `tiny_voca.annotate`)

`prepare` tracks the pitch of every clip and computes the training features. `annotate` finds where each sound starts and ends, using forced alignment with [wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft), a phoneme recogniser.

That recogniser was trained on simplified phone labels, so each Gujarati phone is mapped to the label it actually emits (`ALIGNER_LABELS` in `symbols.py`). For example t̪ maps to t, ə to a, and nasal vowels to their oral vowel. This raised the aligner's confidence from about 0.03 to 0.55 per phone. Clips with weak or implausible alignments are dropped: 5% of the published run.

## 5. Fine-tuning (`scripts/convert_english_checkpoint.py`, `tiny_voca.train`)

tiny-voca is a 4.5M-parameter non-autoregressive model:

- a text encoder;
- duration and prosody predictors;
- two frame transformers;
- a *source-filter* waveform head, where a pitch-driven pulse train is filtered into speech, which is why it is so small.

Instead of training from random weights, the released English model is converted:

- **Carried over:** everything that does not depend on language or voice, 99.7% of the parameters.
- **Phonemes:** each Gujarati phone starts from its nearest English phone (ʈ from t, ɡʱ from ɡ, a from ɑː). Nasal vowels start from their oral vowel plus a little noise, so the two can drift apart.
- **Voices:** each new voice starts from the English voice nearest in pitch. Reference clips above about 165 Hz start from F2, lower ones from M2.

Training uses a short warm-up, then gradually turns on the adversarial (GAN) losses that make the audio crisp (`--gan-start 1500`, `--gan-ramp 2000`). It runs 25,000 steps at learning rate 2e-4. In early tests the converted start reached a validation loss after 20 steps that training from scratch needed far longer to reach (mel loss 0.86 vs 2.05).

The tiny-voca code needs a small patch for Gujarati (`tiny_voca_patch/gujarati.patch`):

- a front-end switch (`TINY_VOCA_FRONTEND=gujarati`) and the aligner labels;
- Gujarati sentence splitting (including ।);
- a fix so pulse generation works on Apple GPUs.

## 6. Output

`tiny_voca.infer` writes sample sentences in each voice. `tiny_voca.export` writes the ONNX graph. See [USING_THE_MODEL.md](USING_THE_MODEL.md).

## Numbers from the published run

| Stage | Result |
|---|---|
| Generated | 1,623 sentences, about 2.0 h (643 on an Apple M-series Mac, 980 on a Colab T4) |
| Word check | 1,297 accepted at first; 1,561 (1.92 h) after two redo rounds |
| Alignment | 1,329 train (1.46 h), 78 validation, 80 test clips |
| Training | 25,000 steps from the English weights |
