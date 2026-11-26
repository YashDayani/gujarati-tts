# Licences and attributions

## What you may do

| Part | Licence | In short |
|---|---|---|
| Code: `src/`, `scripts/`, `pipeline/`, `demo/`, `tools/`, `tests/`, `notebooks/` | [Apache-2.0](../LICENSE) | Use, change, sell; keep the licence and notices |
| `vendor/tiny_voca/`, `tiny_voca_patch/` | Apache-2.0, © n4ze3m | Upstream [tiny-voca](https://github.com/n4ze3m/tiny-voca) and changes to it |
| `models/` (trained weights) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Use, change, sell; credit this project; share changes under the same licence |
| `dataset/`, `samples/` | CC BY-SA 4.0 | Same |
| `voice/` (reference recordings) | CC BY-SA 4.0 | Same |
| `corpus/` | CC BY-SA 4.0 (Wikipedia sentences) / CC BY 4.0 (Sangraha sentences) | Each sentence records its `source` |

**Credit line** for the model, data or voice: "gujarati-tts by Yash Dayani (github.com/YashDayani/gujarati-tts), CC BY-SA 4.0".

### Why CC BY-SA for the model and data

Part of the training text comes from Gujarati Wikipedia, which is CC BY-SA. The generated speech and the model trained on it are shared under the same terms.

## Third-party components

| Component | Role | Licence | Included here? |
|---|---|---|---|
| [tiny-voca](https://github.com/n4ze3m/tiny-voca) code and English weights | Model architecture, training code, starting weights | Apache-2.0 | Code: yes (`vendor/`); weights: downloaded by the pipeline |
| [ai4bharat/IndicF5](https://huggingface.co/ai4bharat/IndicF5) | Generates the training speech | MIT (gated, accept terms) | No, downloaded |
| [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | Checks the training speech | MIT (gated, accept terms) | No, downloaded |
| [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft) | Times phonemes in the training speech | Apache-2.0 | No, downloaded |
| [facebook/mms-1b-all](https://huggingface.co/facebook/mms-1b-all) | Optional older check (`scripts/filter_asr.py`) | CC BY-NC 4.0 | No; not used by the pipeline |
| Gujarati Wikipedia | Sentence text | CC BY-SA 4.0 | Yes (`corpus/`) |
| [ai4bharat/sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) (verified) | Sentence text | CC BY 4.0 | Yes (`corpus/`) |

The checking and alignment models are only used to select and time the data. None of their weights are part of the trained model.

## The voice

The voice in `voice/`, `dataset/`, `samples/` and `models/` is Yash Dayani's own, recorded for this project and published under CC BY-SA 4.0 with their consent.

Please do not use it to impersonate Yash or anyone else, to deceive people, or to make it seem that they said something. This is a request, on top of the licence, and is in any case the law in many places.
