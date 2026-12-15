# Phase 3: end-to-end stutter correction

Status: Stages 1 (analysis and text correction) and 2 (corrected speech in the speaker's voice) are done. Stage 3 (evaluation) is done except the human listening test, which is running. Stage 4 (demo) is not started.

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
| small, verbatim + guard | rules | 8.0 [6.3, 9.8] | 2.7 | 1.4 | 3.8 | 0.916 | −0.1 [−3.5, +2.6] |
| small, verbatim + guard | rules + detector | 8.0 [6.3, 9.8] | 2.7 | 1.4 | 3.8 | 0.916 | −0.1 [−3.5, +2.6] |
| small, plain (**Whisper alone**) | none | 8.1 [5.6, 11.1] | 3.2 | 1.1 | 3.8 | 0.917 | — |
| small, plain | rules | 6.2 [4.7, 7.9] | 2.6 | 1.9 | 1.7 | 0.922 | −1.9 [−3.8, −0.5] |
| small, plain | LLM (Groq gpt-oss-120b) | 5.7 [4.4, 7.3] | 2.6 | 2.1 | 1.1 | 0.923 | −2.3 [−4.3, −0.9] |
| **small, plain** | **LLM, deletion-only (chosen on dev)** | **5.7 [4.3, 7.3]** | 2.5 | 2.1 | **1.0** | **0.923** | **−2.4 [−4.3, −0.9]** |
| large-v3-turbo, verbatim | none | 15.7 [8.7, 24.7] | 3.8 | 0.2 | 11.7 | 0.924 | +7.7 [+0.9, +16.4] |
| large-v3-turbo, verbatim | rules | 8.0 [4.3, 13.3] | 1.9 | 2.4 | 3.8 | 0.933 | −0.0 [−4.3, +5.4] |

Embedding cosine is all-MiniLM-L6 similarity to the intended text. The rules rows include the ellipsis/dash split added in Stage 2 ("can you...can you" is one Whisper token); it moved plain + rules from 7.1% to 6.2% on test, so the earlier number is superseded.

**Rules vs LLM, chosen on dev** (17 speakers, 102 utterances). Test was scored once, for the two plain-decode LLM rows only, because Groq's free daily token quota (200k for gpt-oss-120b) made every extra variant cost a day.

| Dev: ASR | Correction | WER % [95% CI] | Insertions /100 | Words the LLM invented |
|---|---|---:|---:|---:|
| small, plain | none | 5.9 [4.7, 7.3] | 2.7 | — |
| small, plain | rules | 5.0 [3.9, 6.2] | 1.8 | 0 (cannot) |
| small, plain | LLM | 4.7 [3.8, 5.6] | 1.3 | 3 |
| **small, plain** | **LLM, deletion-only** | **4.7 [3.8, 5.6]** | 1.3 | 0 (projected out) |
| small, verbatim + guard | LLM | 5.5 [4.6, 6.3] | 1.8 | 1 |
| small, verbatim + guard | LLM + detector hints | 6.5 [5.6, 7.5] | 2.6 | 24 |
| small, verbatim + guard | LLM + detector hints, deletion-only | 6.2 [5.2, 7.1] | 2.2 | 0 |

The LLM, model `openai/gpt-oss-120b` at temperature 0, is told to delete disfluencies only; any word it adds is removed by aligning its output back onto the spoken words. On test it invented 9 words in 198 utterances and had 0 failed requests.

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

**2. Final text = plain decode + LLM, deletion-only (chosen on dev); rules as the offline fallback.** On dev the LLM beat the rules by 0.3 points (4.7 vs 5.0) and the deletion-only version tied the free one, so the tie went to deletion-only, which cannot hallucinate. On test both are clearly better than Whisper alone (LLM −2.4 [−4.3, −0.9], rules −1.9 [−3.8, −0.5]). The gap between them is small and their CIs overlap.

The rules stay in the product for three reasons. They need no network, API key or quota, they run in under 1 ms, and private audio must never be sent to a third party: the user's own recordings in Stage 2 were corrected with rules only.

**2b. Detector hints hurt the LLM** (dev 6.5% vs 5.5% without). With "possible disfluency at word i" hints the model became more aggressive and also invented 24 words. Deletion-only projection removes the inventions but not the over-deletion.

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
- The LLM test rows cover the plain decode only (daily quota). The verbatim-decode LLM variants were dev-only, and they lost there.
- The LLM output is cached (`outputs/llm_cache`, not committed), so the numbers are reproducible without new API calls. A different Groq model version would change them.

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

## Stage 2: corrected speech in the speaker's own voice

### The systems (`src/fluency/stage2.py`, `src/fluency/synth/`)

```
stuttered audio ─► Stage 1 pipeline ─► corrected text ──────────────┐
       │                                                            ▼
       └─► reference picker ─► ≤10 s fluent clip ─► A: Kokoro-82M TTS ─► Seed-VC (voice conversion)
                                                    B1: F5-TTS   (zero-shot clone, needs ref transcript)
                                                    B2: XTTS-v2  (zero-shot clone)
```

- **Option A: generic TTS, then voice conversion.** Kokoro-82M speaks the text in a stock voice, gender-matched by the reference's median F0 (≥ 165 Hz → female voice). Seed-VC v1 then converts it to the speaker's timbre in 30 diffusion steps. Intelligibility comes from a strong TTS, and only the timbre comes from the speaker.
- **Option B: zero-shot cloning.** F5-TTS (`F5TTS_v1_Base`, 32 flow steps) and XTTS-v2 (temperature 0.65, seed 0) read the text directly in the reference voice. XTTS-v2 is loaded from the HF cache.
- **Isolation.** Each system has its own Python 3.11 venv (`synth/setup_envs.sh`), because their torch and transformers pins conflict: Seed-VC needs torch 2.4 and transformers 4.46, XTTS needs transformers < 4.58. The main process sends JSONL jobs and reads back JSONL results.

**Automatic reference choice (`reference.py`).** The reference is the longest stretch of the speaker's audio that passes three fluency tests:
- the detector's frame P(disfluent) is below 0.3;
- no verbatim-transcript edit falls within 0.3 s of the stretch;
- no word gap is longer than 0.8 s, which would suggest a block.

Among those stretches, it takes the least noisy one. SNR is measured against a stretch-local noise floor, and a stretch is acceptable when SNR ≥ min(20 dB, best − 6 dB).

The reference is 3–10 s. The 10 s cap matters: F5-TTS clips references longer than about 12 s, and the clipped words then leak into its output. Picked references averaged 9.4 s at 31 dB SNR.

**Text.** Every system speaks the Stage 1 rules output. The Groq LLM (the Stage 1 winner) is not used here, so that the API key never goes to Kaggle and private speech is never sent to a third party.

### Evaluation

**Data.** LibriStutter test speakers: 33 speakers, 2 stuttered utterances each, 66 items. The reference is cut from a *different* utterance by the same speaker. "Real fluent speech" is the original LibriSpeech recording of the same sentence.

**Metrics.**
- **Speaker similarity:** ECAPA (speechbrain) cosine between the output and the speaker's real fluent speech. The ceiling row is the same score between the reference and the real speech, i.e. what a perfect clone could reach.
- **Naturalness:** UTMOS22.
- **WER vs intended text:** transcribed by Whisper-large-v3-turbo, a different model from the pipeline's, so the pipeline is not marking its own work.
- **Disfluent share:** share of frames the Stage 1 detector flags at threshold 0.3.
- **Prosody:** F0 RMSE in cents after MFCC-DTW alignment with the real speech, and speaking rate (words per VAD-second) as a ratio to the real speech.
- **Speed:** RTF on a T4. Option A includes Kokoro's time.

**Statistics.** 95% CIs come from a cluster bootstrap over speakers. Deltas use a paired bootstrap.

### Results (LibriStutter test speakers, Kaggle T4)

| Row | Speaker sim. ↑ | UTMOS ↑ | WER vs intended ↓ | Disfluent share ↓ | F0 RMSE (cents) ↓ | Rate ratio | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ceiling (reference vs real fluent) | 0.797 [0.766, 0.826] | | | | | | |
| Stuttered input | — | 3.83 | 4.8% | 19.4% | — | 0.92 | |
| Real fluent speech | — | 4.14 | 1.7% | 0.7% | — | 1.00 | |
| Kokoro alone (before VC) | 0.102 | 4.46 | 5.6% | 0.7% | 469 | 1.05 | 0.03 |
| **A: Kokoro + Seed-VC** | 0.696 [0.664, 0.729] | 3.98 [3.87, 4.07] | **5.2%** [3.7, 6.8] | 0.9% | **376** | 1.03 | **0.39** |
| **B1: F5-TTS** | **0.745** [0.712, 0.779] | 3.75 [3.65, 3.86] | 5.7% [4.1, 7.4] | 0.9% | 440 | 1.07 | 0.55 |
| **B2: XTTS-v2** | 0.589 [0.564, 0.613] | **4.04** [3.95, 4.12] | 6.5% [4.5, 8.5] | 1.4% | 547 | **1.00** | 0.48 |

| Δ vs A [95% CI] | Speaker sim. | UTMOS | WER (points) | RTF |
|---|---:|---:|---:|---:|
| B1: F5-TTS | **+0.049** [+0.037, +0.061] | −0.22 [−0.31, −0.13] | +0.5 [−0.2, +1.2] | +0.15 |
| B2: XTTS-v2 | −0.107 [−0.138, −0.078] | +0.06 [−0.04, +0.17] | +1.3 [+0.4, +2.2] | +0.09 |

Similarity of the stuttered input is not reported: LibriStutter splices stutters into the very recording used as "real fluent speech", so it scores 0.99 trivially.

### Real speech: the author's own voice (case study, run locally only)

The same three systems were run on the author's own recordings, on a Mac CPU and fully offline:
- **Reference pool:** about 90 s of fluent reading.
- **Inputs:** 10 scripted sentences with deliberate repetitions, prolongations and blocks (`docs/recording_script.md`).
- **Comparison:** the same 10 sentences read fluently.

Under the project's privacy rule, these recordings never leave the machine (no Kaggle, no Groq). The audio, its transcripts and the per-item scores are not in this repository.

**Author's own voice, 10 scripted sentences** (one speaker, Mac CPU; 95% CIs bootstrapped over sentences; summary numbers only). The automatically picked reference was 9.7 s at 34.7 dB SNR, and the input was corrected by the rules (no LLM).

| Row | Speaker sim. ↑ | UTMOS ↑ | WER vs intended ↓ | Disfluent share ↓ | F0 RMSE (cents) ↓ | Rate ratio | RTF (Mac CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ceiling (reference vs real fluent) | 0.664 [0.639, 0.688] | | | | | | |
| Stuttered input | — | 2.64 [2.34, 2.94] | 15.7% | 83% | 335 | 0.47 | |
| Real fluent speech | — | 3.73 [3.61, 3.84] | 0% | 6% | — | 1.00 | |
| A: Kokoro + Seed-VC | 0.450 [0.423, 0.479] | 4.24 [4.17, 4.30] | 2.5% [0, 7.5] | 0% | **290** | 1.25 | 10.1 |
| B1: F5-TTS | **0.546** [0.518, 0.574] | **4.31** [4.29, 4.34] | 0% | 0% | 382 | 1.22 | 10.3 |
| B2: XTTS-v2 | 0.336 [0.321, 0.352] | 4.26 [4.17, 4.33] | 0% | 0% | 564 | **1.03** | **1.9** |

- **Text correction worked on real speech.** All 10 rules-corrected sentences matched the intended text, after the ellipsis fix (failure mode 4 below). Before that fix it was 9 of 10.
- **The ranking matches the public set.** F5-TTS is most similar (+0.097 [+0.045, +0.146] over A), and XTTS-v2 is least similar but keeps the real speaking rate. However, every system reaches a smaller share of the ceiling here than on LibriStutter (F5 79% vs 93%). Cloning a non-audiobook voice from 10 s is harder.
- **The clones are faster and lower-pitched than the real speech.** Kokoro and F5 speak about 22–25% faster than the author's fluent reading. F5 lowers pitch by about 3 semitones and A by about 1.8.
- **On a laptop CPU only XTTS-v2 is usable interactively** (RTF 1.9). Seed-VC and F5 are about 10× real time.

### What this means (decisions to defend)

**1. There is no single winner. The choice depends on the use.**
- **F5-TTS (B1) sounds most like the speaker** (+0.049 over A, 93% of the way from Kokoro's stock voice to the ceiling vs 85% for A). It is the least natural of the three by UTMOS.
- **XTTS-v2 (B2) is the most natural and matches speaking rate best,** but it sounds least like the speaker and has the most word errors.
- **Kokoro + Seed-VC (A) has the lowest WER, F0 error and latency,** and is second on similarity.

For a tool whose user wants to hear *themselves* speaking fluently, similarity matters most, so **B1 (F5-TTS) is the default**. A is the fallback when F5 fails or speed matters.

**2. Text correction errors, not synthesis, dominate WER.** Kokoro alone, which speaks the corrected text in a stock voice, already scores 5.6%. All the cloned systems are within about 1 point of that. Better text correction (the Stage 1 LLM) would lower every system's WER.

**3. All systems remove disfluency.** The detector's disfluent share drops from 19.4% in the input to about 1%, the same level as real fluent speech (0.7%). This works by design: the systems never see the stuttered audio, only the corrected text and a fluent reference.

**4. UTMOS rewards synthetic cleanliness.** Kokoro alone (4.46) scores above real speech (4.14). UTMOS alone can't tell whether a clone sounds like the person, which is why it is reported next to speaker similarity and a human listening test is planned for Stage 3.

### Failure modes found (and fixed)

1. **F5-TTS spoke words that were not in the target text.** F5 needs the exact transcript of the reference clip. Text sliced from the pipeline's word timestamps sometimes included a word that was only half inside the cut. *Fix:* transcribe the cut itself.
2. **F5-TTS leaked reference words into every output on references longer than 12 s.** F5 silently clips long references, so the transcript no longer matched the audio. *Fix:* 10 s cap for all systems. Before the fix, WER on the author's own recordings was 32%; after it, 0%.
3. **F5-TTS babbled for 58 s on one public speaker.** Whisper stopped after 6 of the 15 words in that speaker's reference. F5 sets output length from the ratio of transcript length to reference duration, so the short transcript stretched the output. *Fix:* if the transcript covers less than 80% of the words the timestamps place in the cut, try the verbatim decode, then fall back to the timestamp text. Only that speaker's 2 items were regenerated, which took F5 from 11.8% to 5.7% WER (`fluency-p3-stage2c`).
4. **The text rules missed "can you...can you".** Whisper writes it as one token. *Fix:* `split_joined` splits on ellipses and dashes before the repetition rules. It also improved Stage 1 (rules 7.1% → 6.2% on test).
5. **Seed-VC on a Mac CPU took 667 s for 5.7 s of audio.** fp16 autocast on CPU is emulated. *Fix:* fp32 and no autocast, bringing it to about RTF 10. MPS fails on Seed-VC's pinned torch 2.4.
6. **The first SNR estimate preferred noisy references.** A global noise floor makes loud background noise look like signal. *Fix:* a stretch-local floor and a relative acceptance rule.

### Caveats

- LibriStutter speakers are read audiobook speech with clean references. Real users will have noisier phone audio.
- Speaker similarity uses one embedding model, ECAPA. It is a proxy, and the human similarity/MOS test is in Stage 3.
- F0 RMSE compares against one real reading. A different but natural intonation is counted as error.
- RTFs come from different hardware for the two parts (T4 for the public set, Mac CPU for the case study) and include model warm-up only once per run.

### Reproduce

```bash
python kaggle/launch.py push --kernel fluency-p3-stage2 --jobs kaggle/jobs/p3_stage2.json --no-data \
  --extra-source fluency-p1-round3 --extra-source fluency-p3-gold --dataset danimarch/libristutter-unchanged \
  --dataset victorling/librispeech-clean --dataset raynardj/librispeech-transcript \
  --pip silero-vad --pip onnxruntime --pip onnx --pip speechbrain --pip jiwer
# own voice, locally (never uploaded):
python -m fluency.my_voice normalise
bash src/fluency/synth/setup_envs.sh
python -m fluency.stage2 build --set my_voice --out-dir data/my_voice/stage2
python -m fluency.stage2 score --out-dir data/my_voice/stage2 --device cpu
```

## Stage 3: evaluation

Stage 3 adds the remaining automatic metrics, per-stage latency, a human listening test, and stress tests that look for where the system breaks. Public numbers come from one Kaggle T4 run (`fluency-p3-stage3`) on the same 66 LibriStutter test items as Stage 2. The author's voice again appears only as summary numbers.

### More automatic metrics: DNSMOS and BERTScore

- **DNSMOS** (Microsoft's non-intrusive model, via `torchmetrics`): SIG = speech quality, BAK = background noise (higher means cleaner), OVRL = overall, plus the P.808 score.
- **BERTScore F1** (roberta-large, rescaled): compares the judge ASR's transcript with the intended text. Both sides go through the same Whisper text normaliser used for WER.

**LibriStutter test speakers** (66 items, 33 speakers; 95% CIs over speakers)

| Row | SIG ↑ | BAK ↑ | OVRL ↑ | P.808 ↑ | BERTScore F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Stuttered input | 3.51 [3.34, 3.62] | 3.96 [3.77, 4.07] | 3.24 [3.08, 3.34] | 3.80 [3.75, 3.85] | 0.949 [0.931, 0.966] |
| Real fluent speech | 3.56 [3.39, 3.66] | 4.00 [3.82, 4.10] | 3.30 [3.15, 3.39] | 3.96 [3.90, 4.01] | 0.970 [0.958, 0.981] |
| Kokoro alone | 3.73 [3.72, 3.74] | 4.22 [4.21, 4.23] | 3.53 [3.51, 3.54] | 4.26 [4.24, 4.28] | 0.931 [0.911, 0.951] |
| A: Kokoro + Seed-VC | 3.62 [3.53, 3.67] | 4.12 [4.06, 4.16] | 3.38 [3.29, 3.43] | 4.02 [3.98, 4.06] | 0.936 [0.919, 0.953] |
| B1: F5-TTS | 3.66 [3.64, 3.69] | 4.15 [4.12, 4.18] | 3.42 [3.38, 3.46] | 4.01 [3.97, 4.05] | 0.924 [0.903, 0.945] |
| B2: XTTS-v2 | 3.66 [3.64, 3.69] | 4.07 [4.02, 4.12] | 3.39 [3.34, 3.43] | 4.02 [3.98, 4.05] | 0.922 [0.900, 0.944] |

**Author's own voice, 10 scripted sentences** (Mac, local only; 95% CIs over sentences; summary numbers only)

| Row | SIG ↑ | BAK ↑ | OVRL ↑ | P.808 ↑ | BERTScore F1 ↑ |
|---|---:|---:|---:|---:|---:|
| Stuttered input | 3.40 | 3.89 | 3.05 | 3.52 | 0.927 |
| Real fluent speech | 3.46 | 3.83 | 3.06 | 3.54 | 1.000 |
| Kokoro alone | 3.61 | 4.20 | 3.40 | 4.02 | 1.000 |
| A: Kokoro + Seed-VC | 3.45 | 3.99 | 3.12 | 3.80 | 0.983 |
| B1: F5-TTS | 3.57 | 4.19 | 3.33 | 3.81 | 1.000 |
| B2: XTTS-v2 | 3.48 | 4.02 | 3.17 | 3.53 | 1.000 |

**What this adds**

- **DNSMOS scores every system at or above real speech, and does not separate them.** The three systems' OVRL CIs overlap. Like UTMOS, DNSMOS rewards studio-clean synthetic audio (Kokoro alone is the "best"), so it can't measure similarity to the speaker. On the author's voice the clones are cleaner than the home recordings (BAK 4.0–4.2 vs 3.8), which is the point of re-synthesis.
- **BERTScore follows WER and adds little.** The ranking is the same as WER (A ≥ F5 ≈ XTTS), with every system at 0.92–0.94. The stuttered input scores fairly high (0.949) because the judge ASR already drops many repetitions when it transcribes.

### Latency per stage

Medians per utterance, warm models (load time listed separately). RTF = processing time ÷ audio duration.
- **T4:** 66 public items, median input 15.2 s.
- **Mac:** the author's 10 sentences, median input 7.3 s. Only timings are reported here.
- **Devices:** the detector (int8 ONNX) and the rules run on CPU on both machines. On the Mac, Kokoro and F5 used Apple's MPS GPU and everything else ran on CPU.

| Stage | T4: median s | T4 RTF | Mac: median s | Mac RTF |
|---|---:|---:|---:|---:|
| VAD (Silero) | 0.15 | 0.01 | 0.02 | 0.00 |
| ASR, verbatim decode (Whisper-small) | 2.27 | 0.15 | 1.78 | 0.25 |
| ASR, plain decode | 2.17 | 0.14 | 1.55 | 0.21 |
| Disfluency detector (CPU, int8 ONNX) | 6.05 | 0.36 | 0.97 | 0.13 |
| Text rules | <0.01 | 0 | <0.01 | 0 |
| **Analysis total** | **10.9** | **0.67** | **4.3** | **0.61** |
| Kokoro TTS | 0.35 | 0.03 | 0.48 | 0.18 |
| Seed-VC | 4.76 | 0.36 | 25.1 | 9.9 |
| F5-TTS | 7.14 | 0.55 | 25.6 | 10.3 |
| XTTS-v2 | 6.60 | 0.48 | 5.19 | 1.9 |
| **End to end, A** (median / p90) | **16.4 / 21.2** | | **29.9 / 39.1** | |
| **End to end, B1 F5** | **18.3 / 23.4** | | **30.3 / 39.4** | |
| **End to end, B2 XTTS** | **17.9 / 22.6** | | **9.8 / 16.9** | |

Model load times: on the T4, Kokoro 17 s, Seed-VC 53 s, F5 33 s and XTTS 33 s; on the Mac, 5–22 s. A server would load each model once.

- **Analysis is not the bottleneck on a GPU, but the detector is.** On Kaggle the detector is the slowest analysis step (6 s). It runs on Kaggle's 2-vCPU CPU, while the Mac CPU runs it in 1 s. Moving it to the GPU, or reusing Whisper's encoder features, is the obvious fix.
- **No system is real-time end to end.** About 16–18 s of processing for a 15 s utterance on a T4 suits "record, then listen back", not live conversation. On a laptop, only XTTS-v2 is practical.

### Human listening test (design; results pending)

The automatic metrics can't say whether a clone *sounds like the person*, so 8–10 volunteer raters score clips on their own phones or laptops.

- **Clips:** only public LibriStutter/LibriSpeech material, never the author's voice. There are 8 sentences from 8 different test speakers, chosen at random (seed 2026) among clips of 13 s or less. Each sentence has 4 versions: real fluent speech, A, B1 and B2.
- **MOS block (8 trials):** each trial plays a 6 s real reference of the speaker, then one clip. The rater scores naturalness 1–5 and similarity to the reference 1–5. A 4-group Latin square gives each rater every sentence once and every condition twice. No rater hears the same sentence twice, so they can't compare versions directly.
- **CMOS block (6 pairs):** A vs B1 ×3 and A vs B2 ×3, on a −3..+3 scale for "which sounds more natural and more like the reference". Sides are randomised per rater.
- **Removing tell-tale cues:** clip names are random, everything is resampled to 16 kHz so the synthetic clips' extra bandwidth doesn't give them away, and loudness is normalised to −23 LUFS. Playback must reach the end before the rater can continue. A session takes about 7–9 minutes.
- **Hosting and collection:** a static page on GitHub Pages. Answers go to a Google Sheet through an Apps Script endpoint, or the rater sends them as a message. `python -m fluency.listening_test score` bootstraps CIs over raters.
- **Reporting rule:** the author also took the test. Main numbers will include all raters and say so, with a sensitivity line excluding the author.

### Where it fails (stress tests)

These are the honest limits. Every condition below is a controlled change to the 66 public test items (33 speakers; 95% CIs over speakers). WER is against the intended text. For the full numbers, see `results/phase3_stage3_stress.json`.

**1. Babble noise: fine to 10 dB SNR, collapses at 0 dB.** Speech from 5 other LibriSpeech talkers was mixed into the stuttered input.

| Babble SNR | WER, Whisper alone | WER, + rules | Detector false alarms on fluent speech |
|---|---:|---:|---:|
| none | 6.7% [4.9, 8.5] | 5.6% [4.0, 7.4] | 0.7% |
| 20 dB | 8.0% | 6.3% | 0.8% |
| 10 dB | 11.4% | 10.4% [6.1, 16.8] | 0.7% |
| 5 dB | 23.5% | 22.4% [15.1, 32.1] | 0.2% |
| 0 dB | 89.9% | 82.6% [63.2, 107] | 0.2% |

- At 0 dB Whisper transcribes the *other* talkers: insertions alone reach 26–33% of words, and some items exceed 300% WER. The corrected text is then wrong, and the clone fluently says the wrong sentence. That is worse than the input.
- **The detector does not invent stutters in noise.** Its false-alarm rate on fluent speech stays at or below 0.8%. Instead it under-reacts: the 0 dB rate is *lower* than the clean one.
- **A noisy reference hurts similarity, not intelligibility.** This test mixes babble into the reference used for cloning (33 items, one per speaker, compared with the same items' normal reference).

| Reference | A: similarity | A: WER | F5: similarity | F5: WER |
|---|---:|---:|---:|---:|
| Normal (~10 s, clean) | 0.680 | 6.5% | 0.731 | 6.5% |
| Babble at 10 dB | 0.564 | 6.8% | 0.598 | 7.6% |
| Babble at 0 dB | 0.381 | 6.7% | 0.326 | 9.0% |

  F5 loses its similarity lead at 0 dB (0.326 vs 0.381), and its UTMOS also drops (3.76 → 3.40–3.48). Its output stays clean (DNSMOS BAK about 4.1), so what degrades is the voice, not the noise level. Seed-VC degrades more gently. The reference picker's SNR filter (Stage 2) exists for this reason, and it can only choose among what the user has recorded.

**2. Very short audio: a short reference still works, but a short recording pool often has no usable reference.**

| Reference length | A: similarity | F5: similarity | F5: UTMOS | WER (A / F5) |
|---|---:|---:|---:|---:|
| Normal (~10 s) | 0.680 | 0.731 | 3.76 | 6.5% / 6.5% |
| 5 s | 0.651 | 0.704 | 3.64 | 6.8% / 7.1% |
| 3 s | 0.614 | 0.643 | 3.56 | 6.7% / 7.9% |
| 1.5 s | 0.544 | 0.535 | 3.55 | 6.8% / 7.5% |

| Fluent audio available | Speakers with a usable reference |
|---|---:|
| 20 s | 32 / 33 |
| 10 s | 25 / 33 (median reference 5.1 s) |
| 5 s | 14 / 33 |

- Neither system broke on a 1.5 s reference (0 failed generations), but similarity drops by a fifth to a quarter. F5's advantage over A shrinks at 3 s and is gone at 1.5 s.
- The bigger practical problem is the **reference picker**. It needs a fluent, voiced stretch above its SNR bar. With 5 s of audio it finds none for 19 of 33 speakers, and the pipeline then has no voice to clone. A user who stutters heavily may produce very little fluent audio, which is the case this tool is for.
- **Not tested: short *inputs*.** The shortest public test utterance is 8.7 s, so there is no measurement here for one- or two-word inputs. Whisper is known to hallucinate on very short clips, so this needs its own test before any real use.

**3. Heavy blocks (silent): the detector misses them, and Whisper fills the gap.** Two silent blocks (room tone from the same recording) were inserted at word boundaries.

| Block length | WER, Whisper alone | WER, + rules | Insertions (Whisper alone) | Share of block frames flagged |
|---|---:|---:|---:|---:|
| none | 6.7% | 5.6% | 3.3% | — |
| 1 s | 14.9% [7.3, 26.5] | 12.5% [5.8, 22.2] | 8.5% | 30% [21, 39] |
| 2 s | 20.2% [10.3, 37.7] | 11.3% [8.4, 14.5] | 12.8% | 27% [17, 36] |
| 4 s | 20.5% [10.6, 37.9] | 11.6% [8.7, 14.8] | 12.9% | 30% [21, 40] |

- **The detector flags only about 30% of block frames.** It was trained on SEP-28k, where a "block" is an audible struggle, not pure silence. A silent block looks to it like a pause. The disfluent-share metric therefore *under-reports* blocks, and the "about 1% disfluent" result from Stage 2 says nothing about them.
- **Whisper hallucinates during long silences.** Insertions rise from 3% to 13%. From 2 s upward the rules recover about half of the damage (20% → 11–12%). At 1 s they help little. At 2 s and above the VAD also splits the utterance into about 3 segments (about 1 at 1 s). That points to segment-edge repetitions the rules can catch, but it was not verified item by item.
- Re-synthesis removes the silence itself (the clone never sees the input audio), but any hallucinated words go into the clone.

**4. Our own evaluation bug, found and fixed.** The first BERTScore run compared raw transcripts with the uppercase, unpunctuated intended text. Kokoro's and F5's punctuated transcripts then scored 0.79–0.81 even at about 6% WER, so the metric measured punctuation rather than meaning. Both sides are now normalised and the scores were recomputed from the stored transcripts (`python -m fluency.stage3 rescore-bert`).

### Caveats

- **Synthetic stress conditions.** Babble is mixed LibriSpeech speech, and blocks are inserted room tone. Real blocks carry tension sounds and real noise is not babble, so these results bracket the problem rather than measure it.
- **Clone stress tests use one item per speaker (33), not 66.** The "Normal" rows above are recomputed on those same 33 items, so the rows compare like with like.
- **Different hardware and inputs for the latency columns.** The Mac and T4 numbers come from different inputs (7 s vs 15 s medians). RTF is the comparable number.
- **Listening-test results will come from a small group of friends**, 8–10 people who are not expert listeners. They will be reported with CIs over raters and with the author's own ratings marked.

### Reproduce

```bash
python kaggle/launch.py push --kernel fluency-p3-stage3 --jobs kaggle/jobs/p3_stage3.json --no-data \
  --extra-source fluency-p3-stage2c --extra-source fluency-p1-round3 --extra-source fluency-p3-gold \
  --dataset danimarch/libristutter-unchanged --dataset victorling/librispeech-clean \
  --dataset raynardj/librispeech-transcript --pip silero-vad --pip onnxruntime --pip onnx \
  --pip speechbrain --pip jiwer --pip torchmetrics --pip bert-score
python -m fluency.stage3 rescore-bert --stage2-dir outputs/kaggle/fluency-p3-stage2c/outputs/stage2 \
  --out outputs/kaggle/fluency-p3-stage3/outputs/stage3/stage3_auto_public.json
python -m fluency.stage3 latency --t4 outputs/kaggle/fluency-p3-stage2c/outputs/stage2 \
  --cpu data/my_voice/stage2 --out results/phase3_latency.json
python -m fluency.listening_test build      # once; keeps the answer key private until the test closes
python -m fluency.listening_test score --txt listening_test/answers.txt --author <rater id>
```
