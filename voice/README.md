# The reference voice

These are the recordings the model's voice comes from. Yash Dayani recorded them on a phone, 2 takes of each style.

| Style | Files | Text |
|---|---|---|
| neutral | `neutral1.wav`, `neutral2.wav` | ગુજરાત ભારતના પશ્ચિમ કિનારે આવેલું એક સુંદર રાજ્ય છે. અહીંના લોકો મહેનતુ અને મળતાવડા સ્વભાવના છે. |
| happy | `happy1.wav`, `happy2.wav` | અરે વાહ! આજે તો ખરેખર મજા આવી ગઈ. આટલા દિવસ પછી બધા મિત્રો એક સાથે મળ્યા, કેટલું સરસ લાગ્યું! |
| serious | `serious1.wav`, `serious2.wav` | આ સમાચાર સાંભળીને મન ખૂબ ભારે થઈ ગયું. ક્યારેક જીવનમાં એવી વાતો બને છે, જેને સમજવી બહુ અઘરી હોય છે, ખરેખર. |
| question | `question1.wav`, `question2.wav` | તમે આ વાત પહેલાં ક્યારેય સાંભળી છે? અને જો સાંભળી હોય, તો તમને શું લાગે છે, આ સાચું હશે? |

- The **WAV files** are the trimmed takes the pipeline uses. [`references.json`](references.json) lists them with their exact transcripts.
- [`recordings/`](recordings/) holds the original phone recordings (MP3) as recorded.

To use your own voice instead, see [docs/RECORD_YOUR_VOICE.md](../docs/RECORD_YOUR_VOICE.md).

Licence: CC BY-SA 4.0. Please don't use this voice to impersonate anyone ([docs/LICENSES.md](../docs/LICENSES.md)).
