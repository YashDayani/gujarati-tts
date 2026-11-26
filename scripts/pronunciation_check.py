"""Find words the voice generator mispronounces, by listening with a strong
Gujarati speech recogniser (AI4Bharat IndicConformer, MIT) and lining its
transcript up with the intended text word by word.

One miss is often the recogniser's own mistake. A word that is misheard in
several different clips is very likely said wrong, so words are ranked by how
consistently they fail. Patterns of swapped letters (ઢ heard as ટ, ...) are
counted too: those point at a sound the voice gets wrong everywhere.

    python scripts/pronunciation_check.py --sentences corpus/sentences.jsonl \\
        --audio pron-check-1 --output review/round-1

Writes review/round-1/words.tsv (one flagged word per line, to confirm),
review/round-1/review.html (the same with players for the clips) and
transcripts.jsonl (cached; rerunning only transcribes new clips).

Runs on a CPU (ONNX Runtime). Needs: pip install onnxruntime onnx torchaudio
"""

import argparse
from collections import Counter, defaultdict
import difflib
import html
import json
from pathlib import Path
import re
import unicodedata

from gujarati_voca.audio import comparable, edit_distance

MODEL = "ai4bharat/indic-conformer-600m-multilingual"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


CONSONANT = "[\u0A95-\u0AB9]"


def soften(plain):
    """Spelling variants that sound alike: a nasal written as ન્ or ં before a
    consonant (હિન્દુ / હિંદુ), and the light nasal of plural endings that writers
    and recognisers drop (ઘણાં / ઘણા, હતાં / હતા)."""
    plain = re.sub(f"[નમણ]્(?={CONSONANT})", "ં", plain)
    # spellings of the same sound: દૃ/દ્ર, ષ/શ (both ʃ), ત્ત્વ/ત્વ, ધ્ધ/દ્ધ
    for a, b in (("ૃ", "્ર"), ("ષ", "શ"), ("ત્ત્વ", "ત્વ"), ("ધ્ધ", "દ્ધ")):
        plain = plain.replace(a, b)
    return re.sub("[ંઁ]$", "", plain)


def words(text):
    out = []
    for word in unicodedata.normalize("NFC", text).split():
        plain = soften(comparable(word))
        if plain:
            out.append((word.strip("\"'(),.?!;:—…"), plain))
    return out


def compare(reference, heard):
    """Per reference word: ``(word, ok, what was heard)``. Splits and joins
    (એકંદર heard as એક અંદર) count as correct when the letters agree."""
    ref, hyp = words(reference), words(heard)
    result = []
    matcher = difflib.SequenceMatcher(None, [p for _, p in ref], [p for _, p in hyp], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            result += [(ref[i][0], True, ref[i][0]) for i in range(i1, i2)]
            continue
        if op == "insert":
            continue
        if "".join(p for _, p in ref[i1:i2]) == "".join(p for _, p in hyp[j1:j2]):
            result += [(ref[i][0], True, ref[i][0]) for i in range(i1, i2)]
            continue
        for (word, plain), group in pair_up(ref[i1:i2], hyp[j1:j2]):
            joined = "".join(p for _, p in group)
            # a word heard split in two (એકંદર as એક અંદર) differs only by how the parts are written
            ok = joined == plain or (len(group) > 1 and edit_distance(joined, plain) <= 1)
            result.append((word, ok, " ".join(w for w, _ in group) or "(nothing)"))
    return fix_joins(result)


def fix_joins(result):
    """Two neighbouring words heard as one (કાન પરુ -> કાનપરું) are not
    mispronounced: if one got nothing and its neighbour's 'heard' is the two
    joined, both are fine."""
    for i in range(len(result) - 1):
        (a, ok_a, heard_a), (b, ok_b, heard_b) = result[i], result[i + 1]
        joined = soften(comparable(a + b))
        for empty, other in ((heard_a, heard_b), (heard_b, heard_a)):
            if empty == "(nothing)" and edit_distance(soften(comparable(other)), joined) <= 1:
                result[i], result[i + 1] = (a, True, a), (b, True, b)
    return result


def pair_up(ref, hyp):
    """Give each reference word the run of 0-3 heard words that matches it best
    (dynamic programming over letter edit distance); leftover heard words are
    insertions."""
    inf = float("inf")
    n, m = len(ref), len(hyp)
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if cost[i][j] == inf:
                continue
            if j < m and cost[i][j] + 1.0 < cost[i][j + 1]:                     # extra heard word
                cost[i][j + 1], back[i][j + 1] = cost[i][j] + 1.0, (i, j)
            if i < n:
                plain = ref[i][1]
                for k in range(0, min(3, m - j) + 1):
                    joined = "".join(p for _, p in hyp[j:j + k])
                    step = edit_distance(plain, joined) / max(len(plain), 1)
                    if cost[i][j] + step < cost[i + 1][j + k]:
                        cost[i + 1][j + k], back[i + 1][j + k] = cost[i][j] + step, (i, j)
    pairs, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj = back[i][j]
        if pi < i:
            pairs.append((ref[pi], hyp[pj:j]))
        i, j = pi, pj
    return pairs[::-1]


def letter_swaps(said_right, heard):
    a, b = comparable(said_right), comparable(heard)
    swaps = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "replace" and i2 - i1 <= 2 and j2 - j1 <= 2:
            swaps.append(f"{a[i1:i2]}→{b[j1:j2]}")
    return swaps


class Recogniser:
    def __init__(self):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model = AutoModel.from_pretrained(MODEL, trust_remote_code=True)

    def __call__(self, path):
        import soundfile as sf
        from gujarati_voca.audio import resample
        wave, rate = sf.read(path, dtype="float32", always_2d=True)
        wave = resample(wave.mean(1), rate, 16000)
        return self.model(self.torch.from_numpy(wave)[None], "gu", "rnnt")


def write_verdicts(args, texts, clips, cache):
    from gujarati_voca.audio import character_error_rate
    accepted, rejected = [], []
    for clip_id, row in cache.items():
        clip = clips[clip_id]
        text = texts.get(row["text_id"])
        if text is None:
            continue
        misheard = [(w, h) for w, ok, h in compare(text, row["heard"]) if not ok]
        cer = round(character_error_rate(text, row["heard"]), 4)
        seconds = clip.get("seconds", 0)
        rate = len(comparable(text)) / max(seconds, 1e-3)
        allowed = 1 if row["attempt"] >= args.lenient_after else 0
        reasons = []
        if len(misheard) > allowed:
            reasons.append("misheard_words")
        if cer > 0.15:
            reasons.append("cer")
        if not 4.0 <= rate <= 20.0 or seconds > 30:
            reasons.append("length")
        verdict = {"id": clip_id, "attempt": row["attempt"], "text_id": row["text_id"], "voice": row["voice"],
                   "cer": cer, "seconds": seconds, "transcript": row["heard"],
                   "misheard": [f"{w}→{h}" for w, h in misheard], "reasons": reasons}
        (rejected if reasons else accepted).append(verdict)
    for name, rows in (("accepted", accepted), ("rejected", rejected)):
        with (args.audio / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in sorted(rows, key=lambda r: r["id"]):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    hours = sum(r["seconds"] for r in accepted) / 3600
    print(f"verdicts: {len(accepted)} accepted ({hours:.2f} h), {len(rejected)} rejected "
          f"-> {args.audio / 'rejected.jsonl'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", type=Path, default=Path("corpus/sentences.jsonl"))
    parser.add_argument("--audio", type=Path, required=True, help="folder with generated.jsonl and <VOICE>/<text_id>.flac")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-misses", type=int, default=2, help="flag a word misheard at least this often ...")
    parser.add_argument("--min-rate", type=float, default=0.5, help="... and in at least this share of its clips")
    parser.add_argument("--verdicts", action="store_true",
                        help="also accept or reject every clip: writes accepted.jsonl and rejected.jsonl into --audio, "
                             "the inputs of package_parquet.py and of generate_indicf5.py --redo")
    parser.add_argument("--lenient-after", type=int, default=2,
                        help="from this attempt on, one misheard word is allowed (likely the recogniser's own mistake)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    texts = {row["text_id"]: row["text"] for row in read_jsonl(args.sentences)}
    clips = {row["id"]: row for row in read_jsonl(args.audio / "generated.jsonl")}     # last attempt wins
    cache_path = args.output / "transcripts.jsonl"
    every = {(row["id"], row.setdefault("attempt", 0)): row for row in read_jsonl(cache_path)}
    todo = [c for c in clips.values() if (c["id"], c.get("attempt", 0)) not in every]
    print(f"{len(clips)} clips, {len(todo)} to transcribe", flush=True)
    if todo:
        recognise = Recogniser()
        with cache_path.open("a", encoding="utf-8") as stream:
            for number, clip in enumerate(todo, 1):
                path = args.audio / clip["voice"] / f"{clip['text_id']}.flac"
                row = {"id": clip["id"], "attempt": clip.get("attempt", 0), "text_id": clip["text_id"],
                       "voice": clip["voice"], "path": str(path), "heard": recognise(str(path))}
                every[(row["id"], row["attempt"])] = row
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if number % 20 == 0:
                    stream.flush()
                    print(f"  {number}/{len(todo)}", flush=True)

    # judge only the latest take of each clip
    cache = {i: every[(i, c.get("attempt", 0))] for i, c in clips.items() if (i, c.get("attempt", 0)) in every}
    if args.verdicts:
        write_verdicts(args, texts, clips, cache)
    seen, missed, heard_as, where, swaps = Counter(), Counter(), defaultdict(Counter), defaultdict(list), Counter()
    total_words = total_missed = 0
    for row in cache.values():
        if row["text_id"] not in texts:
            continue
        for word, ok, heard in compare(texts[row["text_id"]], row["heard"]):
            seen[word] += 1
            total_words += 1
            if not ok:
                missed[word] += 1
                total_missed += 1
                heard_as[word][heard] += 1
                where[word].append(row)
                swaps.update(letter_swaps(word, heard))

    flagged = [w for w in missed if missed[w] >= args.min_misses and missed[w] / seen[w] >= args.min_rate]
    flagged.sort(key=lambda w: (-missed[w], -missed[w] / seen[w]))
    once = sorted((w for w in missed if w not in flagged and seen[w] == 1), key=lambda w: w)

    with (args.output / "words.tsv").open("w", encoding="utf-8") as stream:
        stream.write("word\tmissed\tclips\theard as\tcorrect pronunciation (fill in, or leave empty if it sounds right)\n")
        for word in flagged:
            variants = ", ".join(f"{h} ({n})" for h, n in heard_as[word].most_common(3))
            stream.write(f"{word}\t{missed[word]}\t{seen[word]}\t{variants}\t\n")

    def players(word, limit=3):
        out = []
        for row in where[word][:limit]:
            out.append(f'<div class="clip"><audio controls preload="none" src="{html.escape(Path(row["path"]).resolve().as_uri())}"></audio>'
                       f'<span>heard: {html.escape(row["heard"])}</span></div>')
        return "".join(out)

    rows = "".join(
        f"<tr><td class='w'>{html.escape(w)}</td><td>{missed[w]} / {seen[w]}</td>"
        f"<td>{html.escape(', '.join(h for h, _ in heard_as[w].most_common(3)))}</td><td>{players(w)}</td></tr>"
        for w in flagged)
    def marked(text_id, heard):
        parts = []
        for word, ok, _ in compare(texts[text_id], heard):
            parts.append(html.escape(word) if ok else f"<mark>{html.escape(word)}</mark>")
        return " ".join(parts)

    all_rows = "".join(
        f"<tr><td><audio controls preload='none' src='{html.escape(Path(r['path']).resolve().as_uri())}'></audio>"
        f"<br><small>{html.escape(r['id'])}</small></td><td class='w'>{marked(r['text_id'], r['heard'])}"
        f"<br><small>heard: {html.escape(r['heard'])}</small></td></tr>"
        for r in sorted(cache.values(), key=lambda r: r["id"]) if r["text_id"] in texts)
    swap_rows = "".join(f"<tr><td class='w'>{html.escape(s)}</td><td>{n}</td></tr>" for s, n in swaps.most_common(15))
    page = f"""<!doctype html><html lang="gu"><head><meta charset="utf-8"><title>Pronunciation review</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;max-width:1100px}}td,th{{border-bottom:1px solid #ddd;padding:6px 8px;vertical-align:top;text-align:left}}
table{{border-collapse:collapse;width:100%}}.w{{font-size:1.3em}}.clip{{display:flex;gap:8px;align-items:center;margin:2px 0}}.clip span{{color:#555;font-size:.9em}}mark{{background:#ffd9a8}}small{{color:#666}}</style></head><body>
<h1>Pronunciation review</h1>
<p>{len(cache)} clips (latest take of each), {total_words} words, {total_missed} misheard ({total_missed / max(total_words, 1):.1%}).
A word is listed when the recogniser misheard it in at least {args.min_misses} clips and at least {args.min_rate:.0%} of the clips it is in.
Listen, then in <b>words.tsv</b> write how each wrong word should be said (in Gujarati), or leave it empty if it sounds right.</p>
<h2>Words to check ({len(flagged)})</h2><table><tr><th>word</th><th>misheard</th><th>heard as</th><th>clips</th></tr>{rows}</table>
<h2>All clips ({len(cache)})</h2><p>Every test clip with the sentence it should say and what the recogniser heard. Misheard words are marked.</p>
<table><tr><th>clip</th><th>should say / heard</th></tr>{all_rows}</table>
<h2>Most common letter swaps</h2><p>A swap that shows up across many words points at one sound said wrong everywhere.</p>
<table><tr><th>written → heard</th><th>times</th></tr>{swap_rows}</table></body></html>"""
    (args.output / "review.html").write_text(page, encoding="utf-8")
    summary = {"clips": len(cache), "words": total_words, "misheard": total_missed,
               "misheard_share": round(total_missed / max(total_words, 1), 4), "flagged_words": len(flagged),
               "misheard_once_only": len(once), "top_letter_swaps": swaps.most_common(8),
               "review": str(args.output / "review.html"), "to_fill": str(args.output / "words.tsv")}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
