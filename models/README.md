# Model card: gujarati-voca

A 4.5M-parameter Gujarati text-to-speech model with one voice in three styles.

| | |
|---|---|
| Files | `gujarati-voca.pt` (PyTorch, 17 MB), `gujarati-voca.onnx` (ONNX, 20 MB), `gujarati-voca.json` (ONNX metadata) |
| Architecture | [tiny-voca](https://github.com/n4ze3m/tiny-voca): text encoder, duration and prosody predictors, frame transformers, source-filter waveform head |
| Parameters | 4,536,331 |
| Input | Gujarati text, turned into 69 phonetic symbols by `gujarati_voca` (rule-based) |
| Output | 24 kHz mono waveform |
| Voices | `YASH_NEUTRAL`, `YASH_HAPPY`, `YASH_SERIOUS` |
| Controls | speed, pitch shift, pitch range ("liveliness") |
| Training | Fine-tuned from English tiny-voca for 25,000 steps (lr 2e-4, adversarial losses from step 1,500) on a Colab T4 |
| Training data | 1,329 clips, 1.46 h, synthetic speech by IndicF5 in the speaker's voice, every word checked by IndicConformer ([`dataset/`](../dataset/)) |
| Speed | About 35x (PyTorch) to 100x (ONNX) faster than real time on one Apple M-series CPU |
| Licence | CC BY-SA 4.0 |

## Intended use

- Reading Gujarati text aloud on devices or in browsers where large TTS models are too slow or heavy.
- A starting point for fine-tuning other Gujarati voices. Copy `gujarati-voca.pt` over the converted English checkpoint, or use `--init-from`.
- Research and teaching on small TTS models and synthetic-data distillation.

## Out of scope

- Impersonating the speaker or anyone else, or making it seem they said something.
- Languages other than Gujarati. Latin letters are spelled out; English is not pronounced as English.
- Settings where mispronunciation is harmful (medical or legal readouts) without human review.

## Limitations

- **Pronunciation is rule-based.** Rare compounds, loanwords and names can be wrong; see [docs/PRONUNCIATION.md](../docs/PRONUNCIATION.md).
- **The training data is synthetic.** The model inherits IndicF5's habits and its imitation of the voice, not the speaker's full natural range. Expressiveness is moderate; `pitch_range` 1.2–1.3 helps.
- **Small data.** 1.5 hours is enough for clear speech, but long or unusual sentences can still sound uneven.
- **Number words** for 1–99 follow reference lists not yet reviewed by a native speaker.

## How to use

See [docs/USING_THE_MODEL.md](../docs/USING_THE_MODEL.md). Quickest: `bash demo/start.sh`.

## How it was made

See [docs/HOW_IT_WORKS.md](../docs/HOW_IT_WORKS.md). To reproduce it, or make it with your own voice, see [docs/TRAINING.md](../docs/TRAINING.md).
