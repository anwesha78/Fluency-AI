# Fluency AI

**Real-Time Disfluent Speech Correction and Speaker Identity-Preserving Speech Reconstruction**

Fluency AI is a BTech major project for detecting speech disfluencies, correcting the spoken content while preserving meaning, and reconstructing corrected speech while preserving the original speaker identity.

## Current Status

The project has completed SEP-28k dataset preparation, episode-level train/validation/test splitting, audio coverage auditing, CNN, Wav2Vec2, and HuBERT experiments, temporal-context experiments, Whisper transcript auditing, and ASR feature extraction development.

Phase 1 of the upgrade is complete: the baseline was reproduced, three SSL encoders were fine-tuned and compared, class-imbalance fixes, augmentation and Whisper-feature fusion were ablated, and the final model was tested once (see results/phase1.md).

Phase 2 is complete: robustness to unseen DEMAND noise (macro F1 −16% relative at 0 dB vs −30% for the baseline), an error analysis per confusion pair (docs/error_analysis.md), and ONNX export with int8 quantisation (117 MB, ~87 ms per 3 s clip on an M2 CPU, −1.1 pts macro F1). See results/phase2.md.

Phase 3 Stage 1 (analysis pipeline) is done: Silero VAD → Whisper-small with word timestamps → WavLM int8 detector over sliding 3 s windows → text correction (LLM via Groq with deletion-only projection, chosen on dev; rule-based offline fallback). On LibriStutter (33 unseen speakers), the corrected text scores 5.7% WER against the intended text, 2.4 points [0.9, 4.3] better than Whisper alone (rules alone: 6.2%), and the detector localises stutters with event F1 0.85. The pipeline runs at real-time factor 0.58 on an M2 CPU. See results/phase3.md. Phase 3 Stage 2 regenerates the corrected text in the speaker's own voice from an automatically chosen fluent reference clip (≤10 s). On 33 unseen LibriStutter speakers, F5-TTS gives the highest speaker similarity (0.745 vs a 0.797 same-speaker ceiling), Kokoro + Seed-VC the lowest WER (5.2%), and XTTS-v2 the best naturalness (UTMOS 4.04). All three cut the detector's disfluent share from 19% to about 1%.

## Current Best Acoustic Model

Fine-tuned `microsoft/wavlm-base-plus` (top 4 layers trained, learnable weighted sum of layers,
attention pooling), selected on validation only (`configs/phase1/ft_wavlm.yaml`).

| Test set | Accuracy | Macro F1 [95% CI] | Weighted F1 | Δ macro F1 vs baseline |
|---|---:|---:|---:|---:|
| Full test (2,441 clips) | 73.41% | **63.42%** [59.1, 66.7] | 72.68% | +20.3 pts [+18.6, +23.2] |
| Published subset (1,750 clips) | 74.00% | **63.99%** [58.5, 68.3] | 73.76% | +20.3 pts [+18.3, +23.8] |

The previous best, a frozen `facebook/hubert-base-ls960` with mean pooling, was published at
63.89% accuracy / 44.11% macro F1 on the 1,750 clips. It reproduces at 63.43% / 43.71%.
Per-class F1, confusion matrices, every validation run and the selection rationale are in
[results/phase1.md](results/phase1.md).

## Dataset

The primary dataset is SEP-28k. Clips with at least 2/3 annotator agreement were retained, giving 26,441 usable clips.

An episode-level group split was used to reduce leakage between train, validation, and test sets.

- Train: 21,500 clips / 308 episodes
- Validation: 2,500 clips / 38 episodes
- Test: 2,441 clips / 39 episodes

Audio coverage depends on the source:

| Source | Train | Val | Test |
|---|---:|---:|---:|
| Labelled clips (split definition) | 21,500 | 2,500 | 2,441 |
| Original audio download (Apple's script; dead podcast URLs) | — | — | 1,750 |
| Hugging Face mirror `miosipof/sep28k_full` (`src/prepare_hf_mirror.py`) | 21,341 | 2,430 | 2,441 |

The original download recovered 19,616 clips in total. The published baseline numbers
(63.89% / 44.11%) were measured on **1,750** test clips, not on all 2,441. That 1,750-clip
subset is the complete test set minus 11 episodes. `src/recover_test_subset.py` recovered it
exactly from the published confusion matrix (it is the only possible solution) and writes
`test_1750.csv`. The mirror is missing 229 clips (255 empty files; all of them are listed
in `mirror_missing.csv`). Every mirror row is checked against Apple's labels before it is used.

## Models Evaluated

- Small CNN mel-spectrogram baseline
- Wav2Vec2 baseline
- Wav2Vec2 multi-layer model
- Weighted Wav2Vec2 multi-layer model
- HuBERT baseline
- Weighted HuBERT
- 13-second HuBERT context model
- 13-second HuBERT temporal-attention model

## ASR Investigation

Whisper openai/whisper-small is being investigated as a complementary modality. Transcript analysis showed that acoustic disfluencies are not always represented reliably in ASR text.

Current ASR features include:

- Word count
- Filler count
- Adjacent repeated-word count
- Character repetition count
- Repeated-word rate
- Filler rate
- Average word duration
- Short-word rate

The next major experiment is **HuBERT + ASR multimodal fusion**.

## Seed-VC

Seed-VC has been tested for speaker-identity-preserving speech reconstruction. Initial experiments demonstrated preservation of linguistic content and strong same-speaker similarity.

Seed-VC repositories, model weights, audio, datasets, and virtual environments are intentionally excluded from this repository.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

Scripts run on Windows, macOS and Linux. The device is picked automatically
(CUDA, then Apple Silicon MPS, then CPU); set `FLUENCY_DEVICE=cpu` to override.

Run every script from the repository root:

```bash
python src/evaluate_hubert.py        # evaluate the saved HuBERT baseline on test_audio.csv
python src/hubert_baseline.py        # retrain the HuBERT baseline (overwrites hubert_baseline.pt)
```

## Data Layout

Data, audio and checkpoints are not in git. Place them like this
(or point `FLUENCY_DATA_DIR` at a folder with the same contents):

```text
Fluency-AI/
├── data/
│   └── sep28k/                      # DATA_DIR
│       ├── train.csv, val.csv, test.csv
│       ├── train_audio.csv, val_audio.csv, test_audio.csv
│       ├── test_1750.csv, test_1750_audio.csv, mirror_missing.csv
│       ├── clips/<Show>/<EpId>/<ClipId>.flac   # 3 s clips from the HF mirror (preferred)
│       ├── audio/
│       │   └── <Show>/<EpId>.wav    # full episodes (fallback for the legacy scripts)
│       ├── noise_train/, noise_test/            # ESC-50 folds 1-4 / DEMAND (Phase 2)
│       ├── hubert_baseline.pt       # checkpoints sit next to the manifests
│       └── ...other *.pt, asr_features_*.csv
├── sep28k/                          # raw SEP-28k release (only for sep28k_prepare.py)
│   ├── SEP-28k_labels.csv
│   └── SEP-28k_episodes.csv
└── seed-vc/                         # optional, Seed-VC repo (asr.py demo audio)
```

## Training and evaluation (`src/stutter/`)

All acoustic experiments run through one configurable module. The configs in `configs/`
replace the old per-experiment scripts:

```bash
python -m stutter.train --config configs/phase1/ft_hubert.yaml --set train.epochs=2   # PYTHONPATH=src
python -m stutter.evaluate --run-dir outputs/ft_hubert --split test
python -m stutter.report --runs outputs/* --out results/phase1.md
pytest                                                                                 # tests/
```

- `configs/legacy/*.yaml` reproduce the original frozen-encoder experiments (baseline, weighted, multilayer).
- Experiments are tracked in a local MLflow store (`mlflow.db` at the repo root). Browse them with
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Set `STUTTER_MLFLOW=0` to turn tracking off.
- GPU runs go to Kaggle (`kaggle/launch.py push --kernel <name> --jobs kaggle/jobs/<file>.json`). The `fluency-data`
  kernel builds the dataset from public sources (`src/build_dataset.py`), and job kernels attach it.
  `launch.py pull` downloads the outputs and replays them into MLflow.
- Model selection uses validation macro F1 only. The test set is evaluated once per selected model.

## Known Limitations

- **Batched Whisper feature extraction runs out of memory.** With word timestamps, batched
  generation used up a 15 GB T4 at batch size 16 and 20 GB of Apple MPS memory at batch size 8.
  One clip at a time needs only about 3.4 GB. The root cause was not tracked down, so
  `stutter.asr_cache` defaults to `--batch-size 1`. It gets its speed from sharding the train
  split across GPUs (`--shard k --num-shards n`, then `--merge`). Generation is also capped at
  64 new tokens: a 3 s clip holds about 25 tokens, so the cap only cuts off runaway repetition loops.

## Repository Structure

```text
Fluency-AI/
├── src/
│   ├── config.py      (shared paths + device selection)
│   ├── audio_io.py    (WAV loading via soundfile)
│   ├── ASR and feature extraction
│   ├── SEP-28k preparation and auditing
│   ├── CNN baseline
│   ├── Wav2Vec2 experiments
│   ├── HuBERT experiments
│   ├── Context experiments
│   └── Transcript analysis
├── check_audio_coverage.py
├── inspect_audio.py
├── make_audio_manifests.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Important Files

- src/sep28k_prepare.py — dataset preparation and group-aware splitting
- src/hubert_baseline.py, src/evaluate_hubert.py — original HuBERT baseline, kept unchanged so src/reproduce_baseline.py can rerun it
- configs/legacy/*.yaml — the wav2vec2 and weighted-HuBERT experiments; their old scripts were removed and are in git history
- src/hubert_context.py — 13-second context experiment
- src/hubert_context_attention.py — temporal-attention experiment
- src/asr.py — Whisper ASR
- src/asr_features.py — ASR feature extraction
- src/cache_asr_features.py — resumable ASR feature caching
- src/transcript_error_audit.py — transcript/disfluency audit

## Planned Work

1. ~~Complete efficient ASR feature extraction.~~ Done (`stutter.asr_cache`).
2. ~~Train acoustic + ASR multimodal fusion.~~ Done: no gain over fine-tuned WavLM (results/phase1.md).
3. ~~Robustness to noise, error analysis, ONNX int8 export with CPU benchmarks.~~ Done (results/phase2.md).
4. Implement disfluency-aware text correction.
5. Integrate TTS.
6. Integrate Seed-VC reconstruction.
7. Evaluate the complete pipeline using WER/CER, semantic preservation, disfluency removal, speaker similarity, speech quality, and latency.

## Repository Policy

Large datasets, audio files, downloaded model weights, checkpoints, virtual environments, and generated files are excluded using .gitignore.
