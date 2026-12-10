# Phase 2 results: noise robustness, error analysis, CPU deployment

All results are for the final Phase 1 model (fine-tuned WavLM, `r3_wavlm_s42`) and the reproduced
frozen-HuBERT baseline, on the full SEP-28k test set (2,441 clips). Nothing here feeds back into
model selection.

## 1. Robustness to unseen noise

**Setup.** The test clips are mixed with **DEMAND** recordings at 20, 10, 5 and 0 dB SNR, using
six environments: a kitchen, a field, a cafeteria, a public square, traffic and a bus. DEMAND was
never seen in training; training augmentation used ESC-50 folds 1–4. Each clip always gets the same
environment and noise segment, at every SNR and for both models, so every comparison below is
paired. Source: `python -m stutter.noisy_eval` (Kaggle kernel `fluency-p2-noise`).

### Macro F1 under DEMAND noise (test, 2,441 clips)

| model    | SNR   |   macro F1 | drop vs clean [95% CI]   | relative drop   |
|:---------|:------|-----------:|:-------------------------|:----------------|
| baseline | clean |      0.431 | –                        | –               |
| baseline | 20 dB |      0.409 | -0.022 [-0.037, +0.004]  | -5%             |
| baseline | 10 dB |      0.369 | -0.062 [-0.077, -0.032]  | -14%            |
| baseline | 5 dB  |      0.331 | -0.100 [-0.128, -0.058]  | -23%            |
| baseline | 0 dB  |      0.301 | -0.130 [-0.165, -0.083]  | -30%            |
| final    | clean |      0.634 | –                        | –               |
| final    | 20 dB |      0.625 | -0.009 [-0.022, +0.005]  | -1%             |
| final    | 10 dB |      0.607 | -0.028 [-0.052, -0.004]  | -4%             |
| final    | 5 dB  |      0.574 | -0.060 [-0.087, -0.033]  | -9%             |
| final    | 0 dB  |      0.532 | -0.102 [-0.136, -0.062]  | -16%            |

### Final minus baseline at each SNR (paired)

| SNR   | Δ macro F1 final − baseline [95% CI]   |
|:------|:---------------------------------------|
| clean | +0.203 [+0.186, +0.233]                |
| 20 dB | +0.216 [+0.195, +0.242]                |
| 10 dB | +0.237 [+0.211, +0.266]                |
| 5 dB  | +0.243 [+0.219, +0.269]                |
| 0 dB  | +0.231 [+0.206, +0.261]                |

### Per noise environment at 0 dB (macro F1)

| environment   |   clips |   baseline clean |   baseline 0 dB |   final clean |   final 0 dB |
|:--------------|--------:|-----------------:|----------------:|--------------:|-------------:|
| DKITCHEN      |     386 |            0.366 |           0.336 |         0.623 |        0.551 |
| NFIELD        |     432 |            0.444 |           0.372 |         0.640 |        0.573 |
| PCAFETER      |     418 |            0.424 |           0.113 |         0.574 |        0.281 |
| SPSQUARE      |     391 |            0.450 |           0.311 |         0.670 |        0.572 |
| STRAFFIC      |     412 |            0.428 |           0.238 |         0.668 |        0.552 |
| TBUS          |     402 |            0.452 |           0.351 |         0.622 |        0.584 |

### Per-class F1, final model

| SNR   |   Block |   Interjection |   NoStutteredWords |   Prolongation |   SoundRep |   WordRep |
|:------|--------:|---------------:|-------------------:|---------------:|-----------:|----------:|
| clean |   0.384 |          0.751 |              0.850 |          0.559 |      0.547 |     0.714 |
| 20 dB |   0.357 |          0.744 |              0.850 |          0.562 |      0.544 |     0.694 |
| 10 dB |   0.304 |          0.752 |              0.838 |          0.555 |      0.506 |     0.685 |
| 5 dB  |   0.244 |          0.741 |              0.823 |          0.513 |      0.447 |     0.678 |
| 0 dB  |   0.203 |          0.704 |              0.800 |          0.479 |      0.371 |     0.636 |


**Findings.**
- **The final model degrades about half as fast as the baseline**, relative to its own clean score:
  −16% vs −30% macro F1 at 0 dB, and −4% vs −14% at 10 dB. At 20 dB its drop is within noise
  (−0.009, CI includes 0).
- **The gap to the baseline widens under noise:** +0.203 clean, +0.231 to +0.243 at 10–0 dB.
- **Block suffers most** (F1 0.384 → 0.203 at 0 dB). This fits the error analysis: the model's
  main Block cue is silence, and noise fills the silence.
- **Babble is the hard case.** Cafeteria noise (PCAFETER) at 0 dB roughly halves the final model's
  F1 (0.574 → 0.281) and nearly destroys the baseline (0.424 → 0.113). Competing speech is much
  harder than stationary noise such as a bus or traffic, where the final model loses only 0.04–0.12.
  If the target setting includes other voices (classrooms, clinics), the next training run should
  augment with babble or MUSAN speech.

## 2. Error analysis

The full write-up is in [docs/error_analysis.md](../docs/error_analysis.md). In short:

| Primary cause of the 649 test errors | Errors | Share |
|---|---:|---:|
| Annotators split: at least one voted for the class the model predicted | 454 | 70% |
| Silent clip, no annotation flag (silent block vs. pause) | 69 | 11% |
| Annotators flagged a natural pause | 50 | 8% |
| Annotators flagged poor audio, music, no speech or hard to understand | 50 | 8% |
| Borderline (top probability < 0.5) | 9 | 1% |
| Confident error on unanimous, unflagged labels | 17 | 3% |

- **Block → Fluent (105 errors, the largest pair)** are mostly *voiced* blocks: they contain less
  silence than the blocks the model gets right (short speech in 23% vs 49% of clips).
- **Fluent → Block (47)** are fluent clips that are mostly silent (34% vs 15%), and 30% of these
  errors are low-confidence.
- **SoundRep ↔ Block (40 + 32)** is mostly the two disfluencies occurring in the same 3 s clip,
  which a single-label target cannot represent.

## 3. CPU deployment: ONNX and int8 dynamic quantisation

**Setup.** `python -m stutter.export_onnx` exports the model with raw audio in and logits out;
input normalisation is inside the graph (opset 17). The int8 model quantises MatMul/Gemm weights
to int8 with dynamic activation quantisation. The conv feature encoder stays fp32.

The benchmark (`python -m stutter.benchmark_onnx`) ran on Apple M2 (arm64), macOS 26.0.1, CPU only, with ONNX Runtime 1.32 and PyTorch 2.15:
- batch size 1, using real test clips: 10 warm-up runs, then 100 timed runs;
- each variant in a fresh process, so peak RAM belongs to that variant alone;
- macro F1 measured over all 2,441 test clips.

| Variant | Model size | Latency per 3 s clip, all cores (median) | 1 thread | Real-time factor | Peak process RAM | Test macro F1 | Same prediction as PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| torch fp32 | ~360 MB (state dict + HF weights) | 79 ms (p90 94) | 101 ms | 0.026 | 1074 MB | 0.634 | — |
| onnx fp32 | 361.3 MB | 137 ms (p90 141) | 475 ms | 0.046 | 799 MB | 0.635 | 99.96% |
| onnx int8 | 116.9 MB | 87 ms (p90 89) | 285 ms | 0.029 | 557 MB | 0.623 | 94.7% |

**Quantisation cost:** int8 − fp32 = -0.011 macro F1, 95% CI [-0.022, +0.004]
(paired episode bootstrap). Not significant, but a likely real loss of about 1 point. The
largest per-class losses are WordRep (−0.020) and Block (−0.018).

**Findings.**
- **Every variant runs at least 20× faster than real time** on one laptop CPU (real-time factor
  0.026–0.046 with all cores). Latency is not a deployment blocker.
- **int8 gives the memory win:** a 3.1× smaller file (117 vs 361 MB) and about half the process
  RAM of PyTorch (557 vs 1,074 MB peak).
- **On this Mac, PyTorch fp32 is the fastest variant** (79 ms vs 87 ms for int8 and 137 ms for
  ONNX fp32). PyTorch's matrix multiplications go through Apple's Accelerate library on the M2's
  AMX matrix unit, while ONNX Runtime uses generic NEON kernels. A per-operator profile (1 thread)
  shows the MatMuls taking 49% of ONNX fp32 time. In int8 the MatMuls become cheap and the fp32
  conv feature encoder takes 59%.
- **On x86 or Linux ARM servers without AMX**, int8 is expected to also win on latency. That has
  not been measured here.
- **ONNX fp32 is numerically faithful:** logits within 5e-6 of PyTorch, and the same prediction on
  99.96% of test clips.

## Reproduce

```bash
python -m stutter.noisy_eval --run-dir <run> --snr 20 10 5 0 --noise-dir noise_test --out-dir <out>
python -m stutter.error_analysis --preds <run>/predictions_test.csv --asr asr_features_test.csv
python -m stutter.export_onnx --run-dir <run> --out-dir models/onnx
python -m stutter.benchmark_onnx --run-dir <run> --onnx-dir models/onnx --torch-preds <run>/predictions_test.csv
```
