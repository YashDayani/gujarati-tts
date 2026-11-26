# Training your own voice

One script, [`pipeline/run_all.sh`](../pipeline/run_all.sh), runs every stage on one NVIDIA GPU.
If it stops for any reason (closed window, disconnect, reboot), run it again: finished work
is kept and skipped.

| Where | Time | Cost |
|---|---|---|
| Google Colab, T4 | ~12 h (may need 2–3 sessions) | free |
| Linux or Windows (WSL2), RTX 5060 or better | ~6–7 h | your PC |

Apple Silicon Macs can run each stage, but generation and training share the GPU memory badly; use a CUDA machine.

## Before you start (once)

1. **Your voice:** record the clips in [RECORD_YOUR_VOICE.md](RECORD_YOUR_VOICE.md). To try the pipeline first, skip this: the voice in [`voice/`](../voice/) is used.
2. **Hugging Face:** create an account at huggingface.co. While logged in, open both pages below and accept the terms (approval is automatic):
   - https://huggingface.co/ai4bharat/IndicF5
   - https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
3. **Token:** on Hugging Face, go to Settings → Access Tokens → create a *Read* token. You paste it once.

---

## Option A: Google Colab

1. Open [`notebooks/colab_run.ipynb`](../notebooks/colab_run.ipynb) in Colab: File → Open notebook → GitHub → paste this repository's URL.
2. **Runtime → Change runtime type → T4 GPU.**
3. **Your voice (optional):** in Google Drive, make a folder `gujarati-voice` in My Drive and upload your 8 clips and their `references.json` to it. In cell 2, remove the `#` before the `VOICE_REFS` line.
4. Run the cells in order:
   - **Cell 1** mounts Google Drive. All results are saved in `My Drive/gujarati-voice-work`.
   - **Cell 2** gets the code.
   - **Cell 3** asks for the Hugging Face token.
   - **Cell 4** runs everything. It takes hours; leave the tab open.
5. Use the **Status** cell any time to see progress.
6. When cell 4 prints **All done**, the last cell plays the samples. The model is in `My Drive/gujarati-voice-work/export/`.

**Disconnects are normal** on free Colab. Start a new T4 session and run cells 1–4 again. Finished stages are skipped and training continues from its last save.

## Option B: Linux, or Windows with WSL2

On Windows, the GPU is used through WSL2 (Ubuntu inside Windows).

**Windows only, once:**

1. Update the NVIDIA driver on Windows. Do **not** install a driver inside Ubuntu.
2. In PowerShell as Administrator, run `wsl --install -d Ubuntu-24.04`. Restart, then choose a Ubuntu username and password.
3. Set Settings → System → Power → *never sleep when plugged in* while it runs.

**Then, in Ubuntu or any Linux with an NVIDIA GPU:**

```bash
sudo apt-get update && sudo apt-get install -y git tmux
git clone https://github.com/YashDayani/gujarati-tts ~/gujarati-tts
cd ~/gujarati-tts
tmux new -s voice                       # keeps running if you close the window
bash pipeline/run_all.sh
```

- The first run installs everything (~15 min; asks for your password once for system packages).
- It then asks you to log in to Hugging Face. Run the command it prints, paste the token, and run `bash pipeline/run_all.sh` again.
- To use your own voice: `VOICE_REFS=/path/to/your/references.json bash pipeline/run_all.sh`.
- To leave it running, press `Ctrl-b` then `d`. To come back: `tmux attach -t voice`. To check progress: `bash pipeline/run_all.sh status`.

The results go to `~/gujarati-voca-work/`: `export/` holds the model and `samples/` the test audio.
On Windows you can copy them out with
`cp -r ~/gujarati-voca-work/export ~/gujarati-voca-work/samples /mnt/c/Users/<you>/Downloads/`.

---

## The stages

| Stage | What happens | Output in the work folder |
|---|---|---|
| setup | Two Python environments (IndicF5 needs older libraries), tests, GPU and Hugging Face checks, English tiny-voca weights | `.venv-main`, `.venv-f5` (next to the code), `tiny-voca.pt` |
| 1/6 generate | IndicF5 speaks sentences in your voice until `HOURS` of audio exist | `audio-<speaker>/` |
| 2/6 check | Word-by-word check, then up to `REDO_ROUNDS` rounds of regenerating rejected clips | `review/review.html`, `audio-*/accepted.jsonl` |
| 3/6 package | Trim, level, pack into Parquet | `dataset/` |
| 4/6 prepare + annotate | Pitch and features, then phoneme alignment | `features/`, `annotations/` |
| 5/6 fine-tune | Convert the English model, train `STEPS` steps | `runs/finetune/` (`last.pt`, `inference.pt`) |
| 6/6 samples | 9 sample WAVs and the ONNX export | `samples/`, `export/` |

## Settings

Set as environment variables before the command, e.g. `HOURS=3 STEPS=30000 bash pipeline/run_all.sh`.
In Colab, use `os.environ['HOURS'] = '3'` in cell 2.

| Variable | Default | Meaning |
|---|---|---|
| `WORK` | `~/gujarati-voca-work` (Colab: Drive) | Where everything is written |
| `VOICE_REFS` | `voice/references.json` | Your reference clips |
| `SPEAKER` | `YASH` | Voice names become `SPEAKER_NEUTRAL`, `_HAPPY`, `_SERIOUS` |
| `HOURS` | `2.0` | Hours of teacher speech. More gives a steadier model (3–4 h is better) but takes longer |
| `STEPS` | `25000` | Training steps |
| `BATCH_FRAMES` | `9000` | Lower it (6000) if training runs out of GPU memory |
| `REDO_ROUNDS` | `2` | Regeneration rounds for misheard clips |
| `CARRY_AUDIO` | (none) | A folder of clips generated earlier, to continue from |

Changing a setting after its stage is done has no effect. To redo a stage, delete its
`.done-<stage>` file in the work folder (and the stage's output folder).

## Checking the data yourself

After stage 2, open `review/review.html` in the work folder. It lists every clip with its text, plays the audio, and marks words the recogniser heard differently. Use it to:

- find words the teacher (and therefore the student) says wrongly, and add them to the pronunciation list ([PRONUNCIATION.md](PRONUNCIATION.md));
- spot a bad reference take (if all clips from one take sound odd, re-record it).

## Troubleshooting

| Problem | Fix |
|---|---|
| `No NVIDIA GPU visible` | Colab: pick a T4 runtime. WSL2: update the Windows driver, run `wsl --shutdown`, reopen Ubuntu |
| Hugging Face 401/403, or "Log in to Hugging Face first" | Accept the terms on both model pages with the same account as the token |
| Training runs out of GPU memory | `BATCH_FRAMES=6000` |
| Colab "Service unavailable" / no T4 | Free GPUs are busy; try later |
| A stage failed | Read the end of its log in `<work>/logs/`; run the script again after fixing |
| Everything ran but the voice sounds unlike you | Check the reference clips: quiet room, no noise reduction, exact transcripts ([RECORD_YOUR_VOICE.md](RECORD_YOUR_VOICE.md)) |

## Running a stage by hand

All stages are ordinary scripts with `--help`. Set `TINY_VOCA_FRONTEND=gujarati` for every `tiny_voca` command (prepare, annotate, train, infer, export). The exact commands are in [`pipeline/run_all.sh`](../pipeline/run_all.sh).
