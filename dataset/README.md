---
language: gu
license: cc-by-sa-4.0
task_categories: [text-to-speech]
pretty_name: Gujarati TTS synthetic speech (one voice, three styles)
---
# Dataset: Gujarati synthetic speech

This is the data the model in [`models/`](../models/) was trained on: 1,561 Gujarati sentences, each with its audio.

## What's here

| Split | Clips | Hours | Neutral | Happy | Serious |
|---|---:|---:|---:|---:|---:|
| train (`train-0000{0..3}-of-00004.parquet`) | 1,400 | 1.50 | 932 | 327 | 141 |
| validation | 80 | 0.12 | 40 | 25 | 15 |
| test | 81 | 0.12 | 45 | 16 | 20 |

The audio is 24 kHz mono, 16-bit FLAC, stored inside the Parquet files.
Clips are trimmed of edge silence and levelled to the same loudness.

Of these clips, the aligner kept 1,329 train, 78 validation and 80 test clips for training. The rest had weak alignments.

## How it was made

1. [IndicF5](https://huggingface.co/ai4bharat/IndicF5) (MIT) read each sentence in the voice of the reference recordings in [`voice/`](../voice/):
   - sentences ending in `?` used the question recording;
   - sentences ending in `!` used the happy recording;
   - the rest were spread over neutral, happy and serious.
2. [IndicConformer-600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) transcribed every clip. A clip with a misheard word was generated again, up to two times; clips that still failed are not included.
3. `scripts/package_parquet.py` trimmed, levelled and packed the accepted clips.

Details: [docs/HOW_IT_WORKS.md](../docs/HOW_IT_WORKS.md).

## Columns

| Column | Meaning |
|---|---|
| `id` | `<text_id>_<voice_id>` |
| `text` | The sentence as written |
| `voice_id` | `YASH_NEUTRAL`, `YASH_HAPPY` or `YASH_SERIOUS` |
| `split` | `train`, `validation` or `test` |
| `text_id` | Sentence id in [`corpus/sentences.jsonl`](../corpus/sentences.jsonl) |
| `audio` | `{bytes: FLAC file, path: file name}` |
| `origin`, `teacher_model` | `synthetic`, `ai4bharat/IndicF5` |
| `source`, `source_license`, `source_url` | Where the sentence came from: `wikipedia` (CC BY-SA 4.0) or `sangraha` (CC BY 4.0) |
| `cer` | Character error rate of the recogniser's transcript against the text |
| `seconds` | Clip length after trimming |

## Loading it

```python
import io, pyarrow.parquet as pq, soundfile as sf
table = pq.read_table("dataset/data/validation-00000-of-00001.parquet")
row = table.slice(0, 1).to_pylist()[0]
wave, rate = sf.read(io.BytesIO(row["audio"]["bytes"]))
print(row["text"], row["voice_id"], len(wave) / rate, "s")
```

With 🤗 Datasets: `load_dataset("parquet", data_files={"train": "dataset/data/train-*.parquet", ...})`.

## Text sources

| Source | Clips | Licence |
|---|---:|---|
| [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha), verified Gujarati (AI4Bharat) | 1,534 | CC BY 4.0 |
| Gujarati Wikipedia (`wikimedia/wikipedia` 20231101.gu) | 27 | CC BY-SA 4.0 |

## Licence and use

CC BY-SA 4.0, because part of the text is CC BY-SA.

The voice imitates Yash Dayani, who recorded the reference clips and agreed to publish it. Please do not use it to impersonate them or anyone else ([docs/LICENSES.md](../docs/LICENSES.md)).

## Limits

- All audio is synthetic. It carries IndicF5's imitation of the voice and its occasional habits, such as slightly uneven pacing on long sentences.
- The recogniser check catches misheard words but not every subtle mispronunciation.
- The text is mostly from Sangraha (news and web text) plus conversational sentences. Domain-specific vocabulary is thin.
