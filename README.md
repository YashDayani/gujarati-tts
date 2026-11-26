# gujarati-tts

A small Gujarati text-to-speech model that speaks in one person's voice, in three
styles (neutral, happy, serious). It also contains everything needed to make your own:
the recipe, code, data, documentation and finished model files.

The model has **4.5 million parameters**. The files are **17 MB** (PyTorch) and **20 MB** (ONNX).
It runs faster than real time on an ordinary CPU, and in a web browser through ONNX Runtime Web.
It is a Gujarati version of [tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m.

| | |
|---|---|
| Language | Gujarati (ગુજરાતી), Gujarati script |
| Voices | `YASH_NEUTRAL`, `YASH_HAPPY`, `YASH_SERIOUS` (one speaker; questions get rising intonation) |
| Output | 24 kHz mono |
| Parameters | 4,536,331 |
| Training | Fine-tuned from the English tiny-voca weights for 25,000 steps on 1.5 h of checked speech |
| Speed | ~5 s of audio in 0.15 s (PyTorch) / 0.05 s (ONNX) on an Apple M-series CPU |

**Try it online: [gujarati-tts.vercel.app](https://gujarati-tts.vercel.app)**. Or listen first: [`samples/`](samples/).

---

## Try it in 2 minutes

You need **Python 3.10+**.

```bash
git clone https://github.com/YashDayani/gujarati-tts
cd gujarati-tts
bash demo/start.sh          # Windows: double-click demo\start.bat
```

A page opens at http://localhost:8765. Type Gujarati and pick a style. Use **Liveliness** to
make it less flat. You can play and download each result. Everything runs on your computer.
More options are in [docs/USING_THE_MODEL.md](docs/USING_THE_MODEL.md): Python, the
command line, ONNX and the browser.

## How it was made

```mermaid
flowchart LR
  A["8 short recordings<br/>of one voice"] --> B["IndicF5 reads ~1,600<br/>Gujarati sentences<br/>in that voice"]
  B --> C["IndicConformer checks<br/>every word; bad clips<br/>are made again"]
  C --> D["Rule-based Gujarati<br/>pronunciation + forced<br/>alignment"]
  D --> E["English tiny-voca<br/>fine-tuned on it"]
  E --> F["gujarati-voca.pt<br/>gujarati-voca.onnx"]
```

1. **Record.** One person records 4 styles (neutral, happy, serious, question), 2 takes each, about 10 seconds per clip.
2. **Make training speech.** [IndicF5](https://huggingface.co/ai4bharat/IndicF5), a large open voice-cloning model, reads Gujarati sentences in that voice. A sentence ending in `?` uses the question clip, and one ending in `!` uses the happy clip.
3. **Check it.** [IndicConformer](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) transcribes every clip and compares it word by word with the text. Clips with misheard words are generated again, up to two more times. Clips that still fail are dropped. This step took accepted clips from 80% to 96%.
4. **Text to sounds.** A rule-based Gujarati phonemizer turns text into 69 phonetic symbols. It handles the silent inherent vowel, anusvara, conjuncts, numbers and abbreviations. A wav2vec2 aligner then times each sound in the audio.
5. **Train.** The released English tiny-voca weights are the starting point. 99.7% of the weights carry over, and each Gujarati sound starts from its nearest English sound. This converges far faster than training from scratch.

Each step is explained in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Make your own voice

Two to three hours of recording are **not** needed: eight clips of about 10 seconds are enough.

1. Record the clips in [docs/RECORD_YOUR_VOICE.md](docs/RECORD_YOUR_VOICE.md).
2. Run the pipeline on one NVIDIA GPU:
   - **Google Colab:** open [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) on a free T4.
   - **Linux or Windows (WSL2):** run `bash pipeline/run_all.sh`.

It takes about 12 hours on a T4 or 6–7 hours on an RTX 5060. It runs unattended and resumes after any interruption.
Full guide: [docs/TRAINING.md](docs/TRAINING.md).

## What is in this repository

| Path | What it is |
|---|---|
| [`models/`](models/) | The trained model: `gujarati-voca.pt`, `gujarati-voca.onnx`, `gujarati-voca.json`, and the model card |
| [`samples/`](samples/) | What the model sounds like, and examples of its training audio |
| [`dataset/`](dataset/) | The training data: checked clips with their text, as Parquet |
| [`voice/`](voice/) | The 8 reference recordings the voice comes from, with their transcripts |
| [`demo/`](demo/) | The local web app for testing the model |
| [`web/`](web/) | The online demo at [gujarati-tts.vercel.app](https://gujarati-tts.vercel.app) (ONNX only, deploys to Vercel) |
| [`src/gujarati_voca/`](src/gujarati_voca/) | Gujarati text to phonemes: rules, numbers, the 69-symbol inventory, a pronunciation list |
| [`corpus/`](corpus/) | The 8,324 sentences the training speech is generated from |
| [`pipeline/run_all.sh`](pipeline/run_all.sh) | The whole pipeline in one resumable script |
| [`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) | The same on Google Colab |
| [`scripts/`](scripts/) | Each stage: corpus building, generation, word check, packaging, checkpoint conversion |
| [`tiny_voca_patch/`](tiny_voca_patch/) | The patch that adds Gujarati to tiny-voca, and the script that applies it |
| [`vendor/tiny_voca/`](vendor/) | A patched copy of tiny-voca, used only by the demo |
| [`tools/`](tools/) | Helpers used while building the corpus and notebook |
| [`tests/`](tests/) | Phonemizer tests (`python -m pytest tests`) |
| [`docs/`](docs/) | All guides |

## Known limitations

- **One speaker.** The styles come from how the reference clips were spoken. Questions sound like questions, but the overall range is smaller than a real person's. `pitch_range` 1.2–1.3 sounds livelier.
- **Pronunciation is rule-based.** Common words are right. Some compounds, loanwords and names can be off, for example where the silent inherent vowel goes. Fixes go in a simple word list; see [docs/PRONUNCIATION.md](docs/PRONUNCIATION.md).
- **Gujarati script only.** Latin letters are spelled out letter by letter, and English words are not pronounced as English.
- **Synthetic training data.** The model learned from IndicF5's imitation of the voice, not from hours of real recordings, and it inherits some of IndicF5's habits.

## Responsible use

The voice belongs to a real person who chose to publish it. Please do not use this model
or the recordings to impersonate anyone, to deceive people, or to make content that
pretends to be said by them. If you train your own voice, use only your own voice, or
that of someone who has clearly agreed. Do not train on output from commercial TTS
services whose terms forbid it (for example ElevenLabs or Google Cloud TTS).

## Licences

| Part | Licence |
|---|---|
| Code (everything except the below) | [Apache-2.0](LICENSE) |
| `vendor/tiny_voca/`, the tiny-voca patch | Apache-2.0, © n4ze3m ([tiny-voca](https://github.com/n4ze3m/tiny-voca)) |
| `models/`, `dataset/`, `samples/`, `voice/` | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `corpus/` text | CC BY-SA 4.0 (Gujarati Wikipedia) and CC BY 4.0 ([Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha)) |

Details and attributions: [docs/LICENSES.md](docs/LICENSES.md).

## Credits

- [tiny-voca](https://github.com/n4ze3m/tiny-voca) by n4ze3m: the model architecture, training code and English weights.
- [AI4Bharat](https://ai4bharat.iitm.ac.in/): IndicF5 (speech generation), IndicConformer (word check) and the Sangraha corpus.
- [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) for phoneme alignment.
- Gujarati Wikipedia contributors for the sentence text.
