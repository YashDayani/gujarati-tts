# Recording your voice

The model copies the voice **and the manner** of a few short reference clips. You record
4 styles, 2 takes each: 8 clips of about 10 seconds. These few seconds matter more than
anything else in the project, so take 15 minutes and do them carefully.

**Only record your own voice**, or someone who has clearly agreed: the model will be able to speak as them.

## How to record

- **Where:** the quietest room you have, with soft things around (bed, curtains, a cupboard full of clothes).
  - Avoid fans, AC, traffic, TV and music.
  - Echoey rooms (bathroom, empty room) sound bad.
- **Device:** a phone is fine. Hold it 15–20 cm from your mouth, slightly to the side so your breath doesn't hit it. Use the same place and distance for all clips.
- **App:** iPhone Voice Memos or any Android recorder. Turn **off** any "enhance" or noise-reduction option.
- **Length:** 6–12 seconds each, **never more than 15 seconds**. Leave half a second of quiet before and after.
- **Read exactly what is written.** If you stumble, change a word or cough, record that clip again. The text must match the audio exactly. If you naturally say a different word (e.g. બહુ for ખૂબ), that's fine: write down what you actually said.
- **Speak naturally**, as you would to a friend, not like reading a paper. Clear, but not slow and over-careful. Put real feeling into each style: the model's range can't be bigger than your clips'.

## The lines

| Style | How to say it | Line |
|---|---|---|
| **neutral** | Calm, clear, like explaining something | ગુજરાત ભારતના પશ્ચિમ કિનારે આવેલું એક સુંદર રાજ્ય છે. અહીંના લોકો મહેનતુ અને મળતાવડા સ્વભાવના છે. |
| **happy** | Smiling, warm, some energy (smile while you speak; it is audible) | અરે વાહ! આજે તો ખરેખર મજા આવી ગઈ. આટલા દિવસ પછી બધા મિત્રો એક સાથે મળ્યા, કેટલું સરસ લાગ્યું! |
| **serious** | Slower, lower, heavier, thoughtful | આ સમાચાર સાંભળીને મન ખૂબ ભારે થઈ ગયું. ક્યારેક જીવનમાં એવી વાતો બને છે, જેને સમજવી બહુ અઘરી હોય છે. |
| **question** | Genuinely asking; the voice rises on the questions | તમે આ વાત પહેલાં ક્યારેય સાંભળી છે? અને જો સાંભળી હોય, તો તમને શું લાગે છે, આ સાચું હશે? |

Record each line **twice**: two takes with slightly different delivery work better than one.

## Preparing the files

1. Convert the recordings to WAV (mono, 24 kHz is ideal) and trim long silences. For example, with [ffmpeg](https://ffmpeg.org):

   ```bash
   ffmpeg -i neutral-take1.m4a -ac 1 -ar 24000 neutral1.wav
   ```

2. Put the 8 WAV files in one folder with a `references.json` in exactly this shape. Each `text` must be what you actually said in that take:

   ```json
   {
    "neutral":  [{"audio": "neutral1.wav",  "text": "ગુજરાત ભારતના ..."}, {"audio": "neutral2.wav",  "text": "..."}],
    "happy":    [{"audio": "happy1.wav",    "text": "અરે વાહ! ..."},     {"audio": "happy2.wav",    "text": "..."}],
    "serious":  [{"audio": "serious1.wav",  "text": "આ સમાચાર ..."},     {"audio": "serious2.wav",  "text": "..."}],
    "question": [{"audio": "question1.wav", "text": "તમે આ વાત ..."},    {"audio": "question2.wav", "text": "..."}]
   }
   ```

   [`voice/references.json`](../voice/references.json) is a complete example.

3. Point the pipeline at it with `VOICE_REFS=/path/to/references.json` (see [TRAINING.md](TRAINING.md)).

## Check before training

Listen to each WAV once more with headphones:

- no background hum or clicks;
- no clipped (distorted) loud parts;
- the words are exactly the transcript.

A bad reference spreads into every training clip, so fixing it now saves a 12-hour run.

## Going further

- **More styles** (excited, storytelling, angry, whispering) take three changes:
  1. add a key to `references.json` with its clips and text;
  2. add it to the generator's `--weights` (default `neutral=0.5,happy=0.25,serious=0.25`; add `--weights ...` to the `GEN=` line of `pipeline/run_all.sh`);
  3. add `YASH_<STYLE>` to the voices in `configs/model.json`, and its name to the `--speakers` list in `pipeline/run_all.sh`.
- **A second speaker:** record the same lines (with their consent), make a second `references.json`, and run the pipeline again with a different `SPEAKER` and `WORK`.
