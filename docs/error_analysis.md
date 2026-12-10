# Error analysis: final WavLM model, SEP-28k test set (2,441 clips)

The final model (fine-tuned WavLM, `results/phase1.md`) gets 649 of the 2,441 test clips wrong.
This document breaks those errors down by confusion pair and by cause, with counts. It is
generated from `predictions_test.csv` by `python -m stutter.error_analysis`; the tables at
the end are its output.

## Method

Each misclassified clip gets clip-level **factors** from three independent sources:

| Source | Factors |
|---|---|
| SEP-28k annotations (3 annotators per clip) | whether any annotator voted for the *predicted* class; whether the true label had only 2/3 agreement; the flags NaturalPause, PoorAudioQuality / DifficultToUnderstand / Music / NoSpeech, Unsure |
| The audio (energy VAD, 25 ms frames, −35 dB below the clip's peak) | speech in less than 50% of the clip; a silence of at least 0.5 s |
| The model | top-class probability below 0.5 |

**A factor explains a confusion only if it is over-represented among the errors** compared with
the *correctly classified* clips of the same true class (the enrichment ratio). For example,
64% of Blocks predicted as Fluent contain a silence of at least 0.5 s. That looks like a cause
until you see that 80% of correctly classified Blocks do too: silence is not why these blocks
were missed.

Each error also gets one **primary cause** (first match in a fixed priority order), so the counts
add up. The order is: label ambiguity > audio-quality flags > natural pause > long silence > low
confidence > unexplained.

## Headline

| Primary cause | Errors | Share |
|---|---:|---:|
| Label ambiguity: at least one of three annotators chose the class the model predicted | 454 | 70% |
| Silent clip, model says Block / misses a pause (no annotation flag) | 69 | 11% |
| Annotators flagged a natural pause | 50 | 8% |
| Annotators flagged poor audio, music, no speech or hard to understand | 50 | 8% |
| Borderline (top probability < 0.5), clean labels | 9 | 1% |
| Unexplained: confident error, clean labels | 17 | 3% |

**Seven in ten errors are on clips where the annotators themselves disagreed, and the model sided
with the minority.** Only 17 errors (3%) are confident mistakes on clips with unanimous, unflagged
labels. On this dataset the main ceiling is label reliability (2/3 majority voting over overlapping
disfluency types), not model capacity. Any further gain needs better labels or a target that
reflects the disagreement (soft labels, multi-label), not a bigger model.

## Focus pairs

### Block → Fluent (105 errors, the largest pair: 16% of all errors)

- **The annotators split:** 72% of these clips had at least one "no stuttered words" vote,
  against 35% of correctly classified Blocks (2.1×). 90% had only 2/3 agreement on Block.
- **These are not silent blocks.** Short speech (less than 50% of the clip) occurs in only 23% of
  them, against 49% of correctly classified Blocks (0.5×). Long silences are also *less* common
  (64% vs 80%). The model reliably catches silent blocks and misses **voiced or tense blocks**,
  where speech continues around a short stoppage.
- **Natural pauses** are flagged on 34% (vs 21%, 1.6×): annotators were unsure whether a stoppage
  was a block or a pause.
- **Audio quality is not the cause:** the quality flags are under-represented (25% vs 38%).
- **The model is confident on these errors:** only 9% have top probability below 0.5. A
  confidence threshold would not catch them.

### Fluent → Block (47 errors)

- **The mirror image of the above:** 34% of these fluent clips are mostly silent, against 15% of
  correctly classified fluent clips (2.2×). The model's notion of Block is "a lot of silence".
  Hesitant but fluent speech gets flagged.
- **Low confidence is strongly enriched** (30% vs 2%, 15.6×). Unlike Block → Fluent, a confidence
  threshold would remove a good share of these false alarms.
- 45% had a Block vote (vs 25%, 1.8×).

### SoundRep → Block (40 errors)

- **Weak label signal:** 62% had a Block vote, against 55% of correctly classified SoundReps
  (1.1×). Sound repetitions and blocks co-occur within one 3 s clip (a stoppage before a
  repeated sound), so this pair is largely **co-occurrence that a single-label target cannot
  represent**.
- **Silence is mildly enriched:** a pause of 0.5 s or more in 78% vs 61% (1.3×).
- **Low confidence:** 25% vs 9% (2.7×). The model is genuinely torn between the two classes.

### Block → SoundRep (32 errors)

- **Mostly label overlap:** 81% had a SoundRep vote, against 45% of correctly classified Blocks
  (1.8×).
- **More speech, not less:** only 19% are short-speech clips (vs 49%). These are the voiced blocks
  again, with audible repeated onsets that the model hears as sound repetition.

### Other large pairs

- **Fluent → Interjection (59) and Fluent → Prolongation (44):** 81% and 68% had a vote for the
  predicted class, against 12% of correctly classified fluent clips (6.8× and 5.5×). These clips
  contain a filler or a stretched sound that the majority did not count as a disfluency. The model
  is applying the class *more consistently* than the 2/3 vote.
- **Prolongation → Fluent (42):** natural-pause flags are enriched (45% vs 18%, 2.5×), and 93%
  had only 2/3 agreement.

## What this implies

1. **Soft labels or multi-label training** (train on the 3-annotator vote distribution, and allow
   Block + SoundRep together) target the 70% of errors that come from annotator disagreement.
   This is the most promising next modelling step; it has not been run.
2. **Voiced blocks need more than energy cues.** Longer context (the 13 s context models in the
   repo) or prosodic features (pitch, voicing continuity) around the stoppage.
3. **A confidence threshold** removes a good share of the Fluent → Block and Fluent → Prolongation
   false alarms (30% and 25% of them have top probability below 0.5), at almost no cost to correct
   fluent clips (2% below 0.5). For the correction pipeline (Phase 3) a false alarm is worse than
   a miss, since it would "correct" fluent speech, so this is worth tuning on validation.

## Caveats

- **The factors are automatic.** No clips were listened to for this analysis. The "most confident
  errors" table lists clip IDs for listening, and that is the next step to confirm the
  voiced-block reading.
- The energy VAD treats background noise as speech, so the silence measures are approximate.
- **Whisper transcripts of stuttered audio fall into repetition loops** (for example "Google,
  Google, Google, ..." on a Block clip, and "I don't know" repeated to the 64-token cap). This is
  one more reason ASR features did not help in Phase 1.
- Counts are for one model on one test set (39 episodes). Shares of a few percent are noisy.

## Generated tables

Errors: 649 of 2441 test clips.

### Confusion pairs by size

| pair               |   errors |   % of all errors |
|:-------------------|---------:|------------------:|
| Block → Fluent     |      105 |             16.18 |
| Fluent → Interj    |       59 |              9.09 |
| Fluent → Block     |       47 |              7.24 |
| Fluent → Prolong   |       44 |              6.78 |
| Prolong → Fluent   |       42 |              6.47 |
| SoundRep → Block   |       40 |              6.16 |
| Interj → Fluent    |       33 |              5.08 |
| Block → SoundRep   |       32 |              4.93 |
| Block → Interj     |       26 |              4.01 |
| Block → Prolong    |       19 |              2.93 |
| WordRep → Fluent   |       19 |              2.93 |
| Fluent → WordRep   |       18 |              2.77 |
| SoundRep → WordRep |       18 |              2.77 |
| Prolong → Interj   |       16 |              2.47 |
| WordRep → SoundRep |       16 |              2.47 |
| Prolong → Block    |       15 |              2.31 |
| SoundRep → Fluent  |       14 |              2.16 |
| WordRep → Interj   |       14 |              2.16 |
| SoundRep → Prolong |       13 |              2.00 |
| Prolong → SoundRep |       10 |              1.54 |
| Fluent → SoundRep  |        9 |              1.39 |
| Interj → Block     |        8 |              1.23 |
| Interj → WordRep   |        6 |              0.92 |
| Block → WordRep    |        6 |              0.92 |
| Interj → SoundRep  |        5 |              0.77 |
| SoundRep → Interj  |        5 |              0.77 |
| Prolong → WordRep  |        3 |              0.46 |
| Interj → Prolong   |        3 |              0.46 |
| WordRep → Block    |        3 |              0.46 |
| WordRep → Prolong  |        1 |              0.15 |

### Primary cause per error (exclusive, priority order)

Priority: label ambiguity (annotators split) > audio quality / not speech > natural pause vs. block > silent block vs. pause (audio) > borderline (low confidence) > unexplained.

| primary cause                         |   errors |     % |
|:--------------------------------------|---------:|------:|
| label ambiguity (annotators split)    |      454 | 69.95 |
| silent block vs. pause (audio)        |       69 | 10.63 |
| natural pause vs. block               |       50 |  7.70 |
| audio quality / not speech            |       50 |  7.70 |
| unexplained (confident, clean labels) |       17 |  2.62 |
| borderline (low confidence)           |        9 |  1.39 |

| pair             |   audio quality / not speech |   borderline (low confidence) |   label ambiguity (annotators split) |   natural pause vs. block |   silent block vs. pause (audio) |   unexplained (confident, clean labels) |   total |
|:-----------------|-----------------------------:|------------------------------:|-------------------------------------:|--------------------------:|---------------------------------:|----------------------------------------:|--------:|
| Block → Fluent   |                           12 |                             0 |                                   76 |                         5 |                               10 |                                       2 |     105 |
| Fluent → Block   |                            6 |                             1 |                                   21 |                         9 |                                9 |                                       1 |      47 |
| SoundRep → Block |                            3 |                             3 |                                   25 |                         1 |                                7 |                                       1 |      40 |
| Block → SoundRep |                            3 |                             0 |                                   26 |                         1 |                                2 |                                       0 |      32 |
| Fluent → Interj  |                            4 |                             0 |                                   48 |                         5 |                                2 |                                       0 |      59 |
| Fluent → Prolong |                            1 |                             4 |                                   30 |                         3 |                                6 |                                       0 |      44 |
| Prolong → Fluent |                            2 |                             0 |                                   30 |                         4 |                                6 |                                       0 |      42 |
| Interj → Fluent  |                            0 |                             0 |                                   33 |                         0 |                                0 |                                       0 |      33 |

### Factor rates per pair vs. correctly classified clips of the same true class

Cell: % of the pair's errors with the factor vs % of correctly classified clips of the same true class (enrichment ratio). Factors: **pred_class_has_vote** = an annotator voted for the predicted class; **agreement_2of3** = true label had only 2/3 agreement; **natural_pause** = NaturalPause flagged; **quality_flag** = poor audio / hard to understand / music / no speech flagged; **unsure** = an annotator marked Unsure; **low_speech** = speech in < 50% of the clip; **long_silence** = a silence of >= 0.5 s; **low_confidence** = model top probability < 0.5.

| pair (true → predicted)   |   errors | pred_class_has_vote   | agreement_2of3    | natural_pause     | quality_flag      | unsure          | low_speech        | long_silence      | low_confidence    |
|:--------------------------|---------:|:----------------------|:------------------|:------------------|:------------------|:----------------|:------------------|:------------------|:------------------|
| Block → Fluent            |      105 | 72% vs 35% (2.1×)     | 90% vs 72% (1.3×) | 34% vs 21% (1.6×) | 25% vs 38% (0.6×) | 3% vs 2% (1.3×) | 23% vs 49% (0.5×) | 64% vs 80% (0.8×) | 9% vs 23% (0.4×)  |
| Fluent → Block            |       47 | 45% vs 25% (1.8×)     | 64% vs 38% (1.7×) | 40% vs 41% (1.0×) | 17% vs 24% (0.7×) | 0% vs 2% (0.0×) | 34% vs 15% (2.2×) | 87% vs 72% (1.2×) | 30% vs 2% (15.6×) |
| SoundRep → Block          |       40 | 62% vs 55% (1.1×)     | 57% vs 43% (1.3×) | 10% vs 6% (1.6×)  | 32% vs 33% (1.0×) | 0% vs 0% (–)    | 38% vs 30% (1.3×) | 78% vs 61% (1.3×) | 25% vs 9% (2.7×)  |
| Block → SoundRep          |       32 | 81% vs 45% (1.8×)     | 78% vs 72% (1.1×) | 16% vs 21% (0.7×) | 31% vs 38% (0.8×) | 0% vs 2% (0.0×) | 19% vs 49% (0.4×) | 78% vs 80% (1.0×) | 19% vs 23% (0.8×) |
| Fluent → Interj           |       59 | 81% vs 12% (6.8×)     | 31% vs 38% (0.8×) | 42% vs 41% (1.0×) | 27% vs 24% (1.1×) | 3% vs 2% (1.5×) | 19% vs 15% (1.2×) | 68% vs 72% (0.9×) | 8% vs 2% (4.4×)   |
| Fluent → Prolong          |       44 | 68% vs 12% (5.5×)     | 86% vs 38% (2.3×) | 23% vs 41% (0.6×) | 18% vs 24% (0.8×) | 5% vs 2% (2.0×) | 16% vs 15% (1.0×) | 73% vs 72% (1.0×) | 25% vs 2% (13.1×) |
| Prolong → Fluent          |       42 | 71% vs 30% (2.4×)     | 93% vs 54% (1.7×) | 45% vs 18% (2.5×) | 17% vs 12% (1.3×) | 2% vs 0% (–)    | 7% vs 8% (0.9×)   | 69% vs 71% (1.0×) | 10% vs 8% (1.2×)  |
| Interj → Fluent           |       33 | 100% vs 95% (1.0×)    | 45% vs 23% (2.0×) | 36% vs 47% (0.8×) | 15% vs 15% (1.0×) | 0% vs 1% (0.0×) | 6% vs 22% (0.3×)  | 70% vs 70% (1.0×) | 9% vs 6% (1.6×)   |

### Most confident errors in the focus pairs (for listening)

| pair             | clip                   | votes (B/SR/F/NP)   |   p(pred) |   speech % |   longest silence s | Whisper                                                      |
|:-----------------|:-----------------------|:--------------------|----------:|-----------:|--------------------:|:-------------------------------------------------------------|
| Block → Fluent   | HeStutters/21/48       | 2/0/1/2             |      0.99 |      57.50 |                1.10 | senior year in high school.                                  |
| Block → Fluent   | WomenWhoStutter/96/122 | 2/0/0/0             |      0.97 |      46.67 |                0.90 | behaviors. It takes them                                     |
| Block → Fluent   | StutteringIsCool/40/18 | 3/1/0/0             |      0.96 |     100.00 |                0.00 | I don't know, I don't know, I don't know, I don't know, I do |
| Block → Fluent   | StutterTalk/39/36      | 2/0/1/0             |      0.96 |      53.33 |                1.35 | to the 18-year-old Fred Murray.                              |
| Block → Fluent   | WomenWhoStutter/45/21  | 2/0/1/1             |      0.96 |      42.50 |                1.02 | Thanks for having me.                                        |
| Fluent → Block   | HeStutters/19/124      | 0/0/2/0             |      0.94 |      49.17 |                0.93 | in aphasia class, your mock class.                           |
| Fluent → Block   | StutterTalk/18/10      | 1/0/2/0             |      0.91 |      68.33 |                0.38 | It was on, it was on, it was on, it was on, it was on, it wa |
| Fluent → Block   | StrongVoices/6/113     | 1/0/2/0             |      0.86 |      79.17 |                0.33 | I have a question of...                                      |
| Fluent → Block   | WomenWhoStutter/37/22  | 0/0/3/1             |      0.82 |      52.50 |                1.02 | at Austin when I was growing up.                             |
| Fluent → Block   | MyStutteringLife/0/35  | 0/0/2/1             |      0.77 |      74.17 |                0.38 | The bah, the block and let goes, the hit.                    |
| SoundRep → Block | WomenWhoStutter/19/187 | 0/2/1/0             |      0.90 |      45.00 |                1.07 | to keep people who stammer.                                  |
| SoundRep → Block | StutteringIsCool/73/15 | 1/3/0/1             |      0.82 |     100.00 |                0.00 | easily, I think.                                             |
| SoundRep → Block | HeStutters/21/185      | 1/2/0/0             |      0.81 |      40.83 |                1.02 | people who stutter.                                          |
| SoundRep → Block | WomenWhoStutter/89/1   | 1/2/0/0             |      0.81 |      40.83 |                1.02 | Lang-language?                                               |
| SoundRep → Block | WomenWhoStutter/19/102 | 1/3/0/0             |      0.81 |      26.67 |                1.07 | It's, it's, it's, it's, it's, it's, it's, it's, it's, it's,  |
| Block → SoundRep | StutterTalk/16/27      | 3/0/0/0             |      0.94 |      51.67 |                1.07 | Google, Google, Google, Google, Google, Google, Google, Goog |
| Block → SoundRep | HVSA/0/74              | 2/2/0/0             |      0.89 |      60.83 |                0.72 | Valley Education Foundation.                                 |
| Block → SoundRep | StutterTalk/16/8       | 3/2/0/1             |      0.88 |      55.00 |                1.02 | I am Will Will Wildspeak.                                    |
| Block → SoundRep | WomenWhoStutter/96/54  | 2/1/0/0             |      0.87 |      56.67 |                0.82 | is a Vivian and that's a Vivian.                             |
| Block → SoundRep | WomenWhoStutter/19/52  | 2/2/0/0             |      0.87 |      65.83 |                0.68 | And this is it, this is it, this is it, this is it, this is  |
