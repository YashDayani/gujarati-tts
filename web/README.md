# Online demo

Live at **https://gujarati-tts.vercel.app**.

It is a static page (`index.html`) plus one Python serverless function (`api/speak.py`). The function runs the ONNX model with onnxruntime and the Gujarati phonemizer. It has no PyTorch, so the whole deployment is about 20 MB plus onnxruntime and numpy.

| File | What it is |
|---|---|
| `index.html` | The page: text box, examples, voice, liveliness, speed, pitch, play and download |
| `api/speak.py` | `GET` returns the voices; `POST {text, voice, speed, pitch_range, pitch_shift}` returns a WAV. Text is limited to 600 characters and must contain Gujarati script |
| `requirements.txt` | `onnxruntime`, `numpy` |
| `vercel.json` | Bundles `lib/` and `model/` with the function |
| `build.sh` | Copies the page, the function, the phonemizer and the ONNX model into `web/.deploy/` |

## Deploy your own copy

```bash
bash web/build.sh
cd web/.deploy
vercel link --yes --project <your-project-name>
vercel deploy --prod
```

It works on Vercel's free Hobby plan. A request takes about 0.1–0.2 s of compute for a sentence, plus a second or two when the function starts cold.

To run the same page locally with both model files, use [`demo/`](../demo/) instead.
