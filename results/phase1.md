# Phase 1 results: acoustic disfluency classification (SEP-28k)

Six-way clip classification (Block, Interjection, NoStutteredWords, Prolongation, SoundRep,
WordRep) on 3-second SEP-28k clips, using the episode-disjoint split (train 21,341 / val 2,430 /
test 2,441 clips with audio). **The test set was used once, for the final model only.** Every
selection decision below was made on validation.

## Headline

| | Test (2,441 clips) | Test subset (1,750 clips, as published) |
|---|---|---|
| Published baseline (frozen HuBERT) | — | 63.89% acc / 44.11% macro F1 |
| Reproduced baseline | 62.84% acc / **43.12%** macro F1 [37.6, 46.4] | 63.43% acc / **43.71%** macro F1 [36.7, 47.9] |
| **Fine-tuned WavLM (final)** | 73.41% acc / **63.42%** macro F1 [59.1, 66.7] | 74.00% acc / **63.99%** macro F1 [58.5, 68.3] |
| Δ macro F1, paired bootstrap | **+20.3 pts [+18.6, +23.2]** | **+20.3 pts [+18.3, +23.8]** |

Brackets are 95% CIs from an episode-level cluster bootstrap. Clips from the same podcast episode
are resampled together, because they are not independent. Δ is a paired bootstrap on identical clips.

**Final model:** `microsoft/wavlm-base-plus`; the top 4 transformer layers are fine-tuned with
layer-wise LR decay (0.8), using a learnable weighted sum of all layers, attention pooling and a
256-unit head. Plain cross-entropy, 8 epochs at most, selected on val macro F1 (best epoch 4),
seed 42. Config: `configs/phase1/ft_wavlm.yaml`; run `r3_wavlm_s42`.

**Baseline reproduction.** Bhavesh's unchanged script was rerun on the mirror audio and scored
43.71% macro F1 on the same 1,750 clips, against the published 44.11% (−0.40 pts, well inside the
CI). The 1,750-clip subset was recovered exactly from the published confusion matrix
(`src/recover_test_subset.py`). The new evaluator gives exactly the original script's numbers on
the same checkpoint.

## How the model was selected (validation only)

**Round 1: encoder and recipe** (validation macro F1)

| Run | Val macro F1 |
|---|---:|
| Baseline, original script (frozen HuBERT, encoder accidentally in train mode) | 0.408 |
| Same, with the encoder in eval mode (dropout, LayerDrop and masking off) | 0.434 |
| Weighted HuBERT, original recipe (never evaluated before) | 0.464 |
| Fine-tuned HuBERT-base | 0.549 |
| Fine-tuned wav2vec2-base | 0.558 |
| **Fine-tuned WavLM-base-plus** | **0.620** |

**Round 2: one change at a time on WavLM** (Δ is a paired bootstrap against plain WavLM)

| Change | Val macro F1 | Δ [95% CI] | Decision |
|---|---:|---|---|
| Weighted cross-entropy | 0.595 | −0.024 [−0.050, −0.005] | rejected |
| Focal loss (γ=2) | 0.603 | −0.016 [−0.025, −0.007] | rejected |
| Class-balanced sampler | 0.602 | −0.018 [−0.038, −0.002] | rejected |
| Noise (ESC-50, 5–20 dB) + speed + pitch augmentation | 0.616 | −0.003 [−0.018, +0.008] | no effect |
| SpecAugment (time masking 0.05) | 0.623 | +0.004 [−0.016, +0.018] | carried to round 3 |

All three imbalance fixes hurt significantly. Selecting the checkpoint on macro F1 already favours
the rare classes; reweighting on top of that overshoots, costing more on NoStutteredWords and
Interjection than it gains on Block.

**Round 3: ASR fusion × SpecAugment, 3 seeds each**

| Configuration | Seed scores (42/43/44) | Mean ± SD | 3-seed ensemble | Δ ensemble vs plain |
|---|---|---|---:|---|
| **Plain WavLM** | 0.620 / 0.619 / 0.619 | **0.619 ± 0.000** | 0.619 | — |
| + SpecAugment | 0.623 / 0.610 / 0.624 | 0.619 ± 0.008 | 0.619 | +0.000 [−0.011, +0.012] |
| + Whisper ASR features | 0.616 / 0.618 / 0.613 | 0.616 ± 0.003 | 0.615 | −0.003 [−0.014, +0.007] |
| + both | 0.614 / 0.621 / 0.621 | 0.619 ± 0.004 | 0.621 | +0.002 [−0.011, +0.019] |

No configuration beats plain WavLM beyond seed noise, and averaging three seeds gains nothing.
The selection rule chose the simplest model: one plain WavLM, at the seed fixed in advance (42),
not the seed that scored best on validation. Seeds really differ: about 10% of val predictions
change between them.

Whisper features (word count, fillers, repeated words, word duration) add nothing on top of a
fine-tuned acoustic encoder. A likely reason: the encoder already hears the repetitions and fillers
that Whisper transcribes, and Whisper often normalises disfluencies away in its transcripts.

## Test (test, reported once)

| model       |    n |   acc |   macro F1 | 95% CI         |   weighted F1 |   F1 Block |   F1 Interj |   F1 Fluent |   F1 Prolong |   F1 SoundRep |   F1 WordRep | Δ macro F1 vs baseline [95% CI]   |
|:------------|-----:|------:|-----------:|:---------------|--------------:|-----------:|------------:|------------:|-------------:|--------------:|-------------:|:----------------------------------|
| baseline    | 2441 | 0.628 |      0.431 | [0.376, 0.464] |         0.583 |      0.241 |       0.569 |       0.771 |        0.468 |         0.310 |        0.228 | –                                 |
| **final_wavlm** | 2441 | 0.734 |      0.634 | [0.591, 0.667] |         0.727 |      0.384 |       0.751 |       0.850 |        0.559 |         0.547 |        0.714 | +0.203 [+0.186, +0.232]           |

### Confusion matrix (test): baseline

| true \ pred | Block | Interj | Fluent | Prolong | SoundRep | WordRep |
|---|---|---|---|---|---|---|
| Block | 46 | 25 | 170 | 17 | 14 | 10 |
| Interj | 2 | 193 | 107 | 6 | 0 | 11 |
| Fluent | 13 | 77 | 1147 | 30 | 0 | 11 |
| Prolong | 3 | 23 | 77 | 81 | 5 | 2 |
| SoundRep | 31 | 15 | 80 | 16 | 38 | 8 |
| WordRep | 5 | 26 | 118 | 5 | 0 | 29 |

### Confusion matrix (test): final_wavlm

| true \ pred | Block | Interj | Fluent | Prolong | SoundRep | WordRep |
|---|---|---|---|---|---|---|
| Block | 94 | 26 | 105 | 19 | 32 | 6 |
| Interj | 8 | 264 | 33 | 3 | 5 | 6 |
| Fluent | 47 | 59 | 1101 | 44 | 9 | 18 |
| Prolong | 15 | 16 | 42 | 105 | 10 | 3 |
| SoundRep | 40 | 5 | 14 | 13 | 98 | 18 |
| WordRep | 3 | 14 | 19 | 1 | 16 | 130 |

## Test (test_1750, reported once)

| model       |    n |   acc |   macro F1 | 95% CI         |   weighted F1 |   F1 Block |   F1 Interj |   F1 Fluent |   F1 Prolong |   F1 SoundRep |   F1 WordRep | Δ macro F1 vs baseline [95% CI]   |
|:------------|-----:|------:|-----------:|:---------------|--------------:|-----------:|------------:|------------:|-------------:|--------------:|-------------:|:----------------------------------|
| baseline    | 1750 | 0.634 |      0.437 | [0.367, 0.479] |         0.589 |      0.267 |       0.593 |       0.778 |        0.510 |         0.234 |        0.241 | –                                 |
| **final_wavlm** | 1750 | 0.740 |      0.640 | [0.585, 0.683] |         0.738 |      0.448 |       0.745 |       0.852 |        0.545 |         0.508 |        0.741 | +0.203 [+0.183, +0.238]           |

### Confusion matrix (test_1750): baseline

| true \ pred | Block | Interj | Fluent | Prolong | SoundRep | WordRep |
|---|---|---|---|---|---|---|
| Block | 39 | 23 | 114 | 6 | 12 | 10 |
| Interj | 2 | 153 | 75 | 2 | 0 | 10 |
| Fluent | 11 | 53 | 822 | 21 | 0 | 10 |
| Prolong | 3 | 14 | 35 | 51 | 0 | 1 |
| SoundRep | 28 | 9 | 51 | 11 | 18 | 7 |
| WordRep | 5 | 22 | 100 | 5 | 0 | 27 |

### Confusion matrix (test_1750): final_wavlm

| true \ pred | Block | Interj | Fluent | Prolong | SoundRep | WordRep |
|---|---|---|---|---|---|---|
| Block | 84 | 21 | 62 | 8 | 24 | 5 |
| Interj | 6 | 203 | 21 | 2 | 4 | 6 |
| Fluent | 40 | 52 | 773 | 31 | 8 | 13 |
| Prolong | 10 | 13 | 18 | 58 | 4 | 1 |
| SoundRep | 29 | 3 | 8 | 10 | 61 | 13 |
| WordRep | 2 | 11 | 15 | 0 | 15 | 116 |

## Notes

- **Remaining weak spot: Block.** F1 0.38 on the 2,441-clip test set; 105 of 282 blocks are
  predicted as fluent. Blocks are mostly silence or tension with little acoustic signature in a
  3-second window. Per-pair causes are analysed in `docs/error_analysis.md` (Phase 2).
- **Episode-level CIs are wide** (about ±4 pts) because the test set has only 39 episodes. The
  paired Δ is much tighter because both models see the same clips.
- **Compute:** all training ran on Kaggle 2×T4 from the private `fluency-data` kernel. A WavLM
  fine-tune takes about 20 minutes. Runs are logged to local MLflow (`mlflow.db`).

## Appendix: every validation run

| run                    | best epoch   |   val acc |   val macro F1 |   F1 Block |   F1 Interj |   F1 Fluent |   F1 Prolong |   F1 SoundRep |   F1 WordRep |
|:-----------------------|:-------------|----------:|---------------:|-----------:|------------:|------------:|-------------:|--------------:|-------------:|
| r3_wavlm_spec_s44      | 5            |     0.713 |          0.624 |      0.290 |       0.724 |       0.823 |        0.570 |         0.580 |        0.761 |
| r3_wavlm_spec_s42      | 3            |     0.706 |          0.623 |      0.292 |       0.725 |       0.819 |        0.609 |         0.562 |        0.733 |
| ft_wavlm_aug_spec      | 3            |     0.706 |          0.623 |      0.292 |       0.725 |       0.819 |        0.609 |         0.562 |        0.733 |
| r3_wavlm_spec_asr_s43  | 5            |     0.711 |          0.621 |      0.280 |       0.723 |       0.818 |        0.589 |         0.567 |        0.751 |
| r3_wavlm_spec_asr_s44  | 5            |     0.702 |          0.621 |      0.283 |       0.718 |       0.815 |        0.583 |         0.576 |        0.752 |
| ft_wavlm               | 4            |     0.706 |          0.620 |      0.262 |       0.720 |       0.820 |        0.589 |         0.593 |        0.733 |
| r3_wavlm_s42           | 4            |     0.706 |          0.620 |      0.262 |       0.720 |       0.820 |        0.589 |         0.593 |        0.733 |
| r3_wavlm_s43           | 3            |     0.706 |          0.619 |      0.292 |       0.726 |       0.820 |        0.591 |         0.554 |        0.729 |
| r3_wavlm_s44           | 3            |     0.699 |          0.619 |      0.295 |       0.707 |       0.815 |        0.580 |         0.582 |        0.733 |
| r3_wavlm_asr_s43       | 5            |     0.697 |          0.618 |      0.292 |       0.719 |       0.814 |        0.592 |         0.561 |        0.731 |
| ft_wavlm_aug_wave      | 4            |     0.709 |          0.616 |      0.280 |       0.714 |       0.830 |        0.595 |         0.542 |        0.736 |
| r3_wavlm_asr_s42       | 3            |     0.714 |          0.616 |      0.232 |       0.726 |       0.830 |        0.605 |         0.569 |        0.733 |
| r3_wavlm_spec_asr_s42  | 5            |     0.696 |          0.614 |      0.272 |       0.719 |       0.810 |        0.566 |         0.557 |        0.757 |
| r3_wavlm_asr_s44       | 4            |     0.694 |          0.613 |      0.326 |       0.718 |       0.812 |        0.591 |         0.508 |        0.723 |
| r3_wavlm_spec_s43      | 4            |     0.705 |          0.610 |      0.255 |       0.711 |       0.819 |        0.562 |         0.575 |        0.737 |
| ft_wavlm_focal         | 4            |     0.700 |          0.603 |      0.208 |       0.703 |       0.817 |        0.579 |         0.581 |        0.730 |
| ft_wavlm_balanced      | 2            |     0.668 |          0.602 |      0.295 |       0.688 |       0.778 |        0.587 |         0.558 |        0.704 |
| ft_wavlm_wce           | 3            |     0.628 |          0.595 |      0.276 |       0.690 |       0.710 |        0.578 |         0.601 |        0.715 |
| ft_wav2vec2            | 4            |     0.655 |          0.558 |      0.252 |       0.674 |       0.785 |        0.562 |         0.546 |        0.531 |
| ft_hubert              | 2            |     0.654 |          0.549 |      0.301 |       0.668 |       0.792 |        0.550 |         0.481 |        0.505 |
| legacy_hubert_weighted | 3            |     0.552 |          0.464 |      0.251 |       0.557 |       0.699 |        0.518 |         0.444 |        0.316 |
| frozen_hubert_evalmode | 5            |     0.603 |          0.434 |      0.131 |       0.558 |       0.759 |        0.465 |         0.384 |        0.311 |
| baseline               | –            |     0.592 |          0.408 |      0.127 |       0.547 |       0.746 |        0.470 |         0.291 |        0.270 |
