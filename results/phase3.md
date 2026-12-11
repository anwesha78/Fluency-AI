# Phase 3: end-to-end stutter correction

Status: Stage 1 (analysis pipeline and text correction) is done; the LLM comparison is pending a Groq key (see the end of Stage 1). Stages 2–4 (speech generation in the speaker's voice, full evaluation and demo) are not started.

## Stage 1: pipeline and text correction

### The pipeline (`src/fluency/`)

```
audio ─► Silero VAD ─► Whisper-small (word timestamps) ─► corrected text
            │              ├─ plain decode    ─► rules ─────────┘
            │              └─ verbatim decode ─► disfluency timeline
            └────────────► WavLM detector (ONNX int8) over 3 s windows, hop 0.5 s
```

**`audio.py` (VAD).** Silero VAD splits long audio into speech chunks of up to 25 s, which fit in Whisper's 30 s window. Gaps under 1.5 s stay inside a chunk, because a block is a silence *inside* speech; splitting there would hide it from both Whisper and the detector.

**`asr.py` (ASR).** Whisper normally writes clean text and drops "um" and repetitions. A disfluent text prompt ("Umm, so I- I- I was, uh, th- thinking…") makes it transcribe them as spoken. Raw words are kept and nothing is normalised.

The prompt occasionally sends Whisper into a repetition loop ("thick- thick- thick-…" until the token limit) or makes it stop after "Uh,". A guard (`decode_failed`) catches both: it checks for loops, the gzip compression ratio and coverage of the audio. A chunk that fails is re-decoded without the prompt. This is the same idea as Whisper's own compression-ratio fallback.

**`detect.py` (detector).** This is the Phase 1 WavLM classifier as ONNX int8. It runs over sliding 3 s windows. Each 0.1 s frame takes a Gaussian-weighted average of the windows covering it, weighted towards each window's centre. Frames with P(disfluent) above a threshold become events.

A plain mean was tried first and replaced. The classifier mostly fires when the event sits well inside its window, so fluent neighbouring windows washed real events out.

**`correct.py` (rules).** The rules only ever delete words. The one exception is collapsing a stutter written inside a single token, such as "b-b-but" → "but" or "sssso" → "so". Because nothing is rewritten, the rules cannot paraphrase.

- **Removed whenever seen:** fillers, hyphenated or part-word repetitions, phrase repetitions and word repetitions.
- **Removed only when the detector flags that audio:** ambiguous cases such as "like", a legitimate "had had", or a short real word that is also a prefix of the next word.

Unit tests are in `tests/test_correct.py`.

**`llm_correct.py` (LLM).** This sends the transcript to Groq, optionally with the detector's flags as hints, at temperature 0 with JSON output. The answer is then aligned back onto the words actually spoken ("deletion-only projection"), and any words the model invented are counted.

### Evaluation data

**LibriStutter.** LibriStutter is synthetic stutter spliced into LibriSpeech train-clean-100 audio: sound, word and phrase repetitions, and prolongations. This release has no interjections and no blocks.

- **Speakers:** all 50 are unseen, since the detector was trained on SEP-28k only. They are split by sorted ID into 17 dev speakers (102 utterances) and 33 test speakers (198 utterances), with 6 utterances per speaker drawn with a fixed seed.
- **Reference text:** the original LibriSpeech corpus transcript, i.e. what the speaker meant to say. The transcript CSV first used on Kaggle turned out to be ASR output ("a golf, a society" for "A GULF A SOCIETY"), so the gold `*.trans.txt` were extracted instead (`fluency.libristutter gold`).
- **Selection:** thresholds and the choice of final system were made on dev only. Test was scored once.
- **Statistics:** WER is ratio-of-sums, with 95% CIs from a cluster bootstrap over speakers; deltas use a paired bootstrap.

**SEP-28k test clips.** All 2,441 test clips (real stuttered speech, episodes not seen in training), used to check whether the verbatim prompt makes disfluencies visible in real speech. SEP-28k has no transcripts, so this is the only real-speech text check in Stage 1. Real-speech correction quality will come from your scripted recordings in Stage 3.

### Results (test speakers)

**Text correction on LibriStutter.** 198 utterances from 33 unseen speakers. Lower WER is better. S/D/I are substitutions, deletions and insertions per 100 reference words.

| ASR | Correction | WER % [95% CI] | S | D | I | Embedding cos. | Δ WER vs Whisper alone |
|---|---|---:|---:|---:|---:|---:|---:|
| small, verbatim | none | 29.7 [21.3, 39.2] | 7.3 | 2.5 | 19.9 | 0.866 | +21.7 [+12.6, +31.1] |
| small, verbatim | rules | 15.6 [10.7, 21.4] | 3.2 | 6.9 | 5.5 | 0.884 | +7.5 [+2.5, +13.7] |
| small, verbatim + guard | none | 13.5 [11.7, 15.5] | 2.8 | 1.1 | 9.7 | 0.904 | +5.5 [+1.9, +8.2] |
| small, verbatim + guard | rules | 8.0 [6.4, 9.8] | 2.7 | 1.4 | 3.9 | 0.916 | −0.1 [−3.4, +2.6] |
| small, verbatim + guard | rules + detector | 8.0 [6.4, 9.8] | 2.7 | 1.4 | 3.9 | 0.916 | −0.0 [−3.4, +2.6] |
| small, plain (**Whisper alone**) | none | 8.1 [5.6, 11.1] | 3.2 | 1.1 | 3.8 | 0.917 | — |
| **small, plain** | **rules (chosen on dev)** | **7.1 [4.8, 10.1]** | 3.1 | 1.4 | 2.6 | **0.920** | **−1.0 [−1.7, −0.3]** |
| large-v3-turbo, verbatim | none | 15.7 [8.7, 24.7] | 3.8 | 0.2 | 11.7 | 0.924 | +7.7 [+0.9, +16.4] |
| large-v3-turbo, verbatim | rules | 8.0 [4.3, 13.3] | 1.9 | 2.4 | 3.8 | 0.933 | −0.0 [−4.3, +5.4] |
| small, guarded verbatim | LLM (Groq) | *pending key* | | | | | |

Embedding cosine is all-MiniLM-L6 similarity to the intended text. On dev the ranking was the same; plain + rules scored 5.3% WER.

**Disfluency localisation on LibriStutter.** Test speakers, event threshold 0.3 (chosen on dev by F1 from 0.3–0.7). An annotated stutter counts as found if a detected event overlaps it within 0.5 s.

| Metric | Value |
|---|---:|
| Event recall | 75.5% |
| Event precision | 96.3% |
| Event F1 | 0.846 |
| Frame-level ROC AUC | 0.885 |
| Recall, phrase repetition | 73/82 = 0.89 |
| Recall, sound repetition | 62/75 = 0.83 |
| Recall, word repetition | 72/88 = 0.82 |
| Recall, prolongation | 42/85 = 0.49 |

**Real speech (SEP-28k test).** Share of clips whose Whisper-small transcript shows a disfluency the rules act on, by annotator majority label. 95% CIs are bootstrapped over episodes.

| Label (n) | Plain Whisper | Verbatim prompt |
|---|---:|---:|
| WordRep (183) | 24% [19, 30] | **77% [69, 83]** |
| Interjection (319) | 12% [5, 19] | **76% [68, 84]** |
| SoundRep (188) | 9% [4, 14] | **60% [50, 68]** |
| Block (282) | 4% [2, 7] | 33% [24, 43] |
| Prolongation (191) | 7% [3, 12] | 27% [20, 33] |
| Fluent (1,278): false visibility | 2% [1, 3] | 13% [11, 16] |

**Latency on the M2 Mac CPU.** 12 LibriStutter test utterances, median length 15.1 s, warm models.

| Mode | VAD | ASR verbatim | ASR plain | Detector (int8) | Rules | Total | RTF median (p90) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast (one decode) | 0.05 s | 3.25 s | — | 2.83 s | <1 ms | 6.2 s | 0.40 (0.81) |
| accurate (default) | 0.05 s | 3.41 s | 2.64 s | 2.78 s | <1 ms | 8.6 s | 0.58 (1.03) |

For comparison, on the Kaggle T4 Whisper-small runs at RTF 0.19 and large-v3-turbo at 0.49 (median RTF of a sequential, unbatched loop). The int8 detector runs at RTF 0.65 on Kaggle's 4-core CPU.

### What this means (decisions to defend)

**1. Whisper already removes most synthetic stutters.** Plain Whisper alone scores 8.1% WER against the intended text. Explicit correction must be judged against that baseline, not against the raw verbatim transcript. The verbatim → rules jump (29.7 → 15.6) looks impressive but is the wrong comparison.

**2. Final text = plain decode + rules (chosen on dev).** It is the only system significantly better than Whisper alone, at −1.0 points [−1.7, −0.3]. It also has the fewest insertions, meaning the least leftover disfluency (2.6 per 100 words), and the highest semantic similarity.

**3. The verbatim decode is still needed, but for the timeline, not the text.** On real speech the prompt makes disfluencies visible 3–6× more often: Interjection 12 → 76%, SoundRep 9 → 60%. Without it the demo could not show the user where the stutters are.

The cost is that 13% of fluent clips show a spurious filler or repeat. Some of these are probably real minority-vote interjections that the majority label doesn't capture. That cost doesn't reach the corrected text, which comes from the plain decode.

**4. The decode-failure guard is essential.** Without it, verbatim + rules has 6.9 deletions per 100 words (test). 127 of the 135 extra deletions on dev came from just 5 utterances where Whisper looped or stopped early. The guard re-decoded 15 of 206 test chunks (7%) and brought deletions down to 1.4.

**5. Detector gating of text edits adds nothing measurable** (±0.1 WER at every threshold). LibriStutter contains almost none of the ambiguous cases it exists for ("like", legitimate "had had"). The detector's value in this pipeline is the timeline (event F1 0.85, precision 96%) and, in Stage 2, choosing the clean reference segment for voice cloning.

**6. Prolongations are the detector's blind spot** (recall 0.49). A synthetic prolongation is a stretched phoneme of about 0.5 s, shorter than the classifier's 3 s context. This matches Phase 1, where Prolongation had low F1.

**7. Bigger ASR is not the fix.** large-v3-turbo with rules (8.0%) is no better than small with plain decoding and rules, and costs 2.6× the GPU time.

### Caveats

- LibriStutter is synthetic: stutters are spliced audio with clean boundaries, which is probably why plain Whisper skips them so easily. Real stuttered speech will be harder; your scripted recordings in Stage 3 are the real-speech test.
- LibriStutter has no blocks or interjections, so neither appears in the localisation table.
- The SEP-28k verbatim check ran before the decode guard existed. On 3 s clips the guard rarely triggers, so the effect should be small.
- The LLM corrector is implemented and cached but not yet scored: the Groq key isn't in this repo's `.env`.

### Reproduce

```bash
python kaggle/launch.py push --kernel fluency-p3-stage1 --jobs kaggle/jobs/p3_stage1.json \
  --extra-source fluency-p1-round3 --dataset danimarch/libristutter-unchanged \
  --dataset raynardj/librispeech-transcript --pip silero-vad --pip onnxruntime --pip onnx
python kaggle/launch.py push --kernel fluency-p3-gold --jobs kaggle/jobs/p3_gold.json --cpu --no-data \
  --dataset danimarch/libristutter-unchanged --dataset victorling/librispeech-clean
PYTHONPATH=src python -m fluency.eval_text [--llm]            # -> results/phase3_stage1.json
PYTHONPATH=src python -m fluency.latency AUDIO... --mode accurate   # Mac CPU latency
PYTHONPATH=src python -m fluency.pipeline my_audio.wav        # one file
```
