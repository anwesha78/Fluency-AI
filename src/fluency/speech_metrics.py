"""Objective metrics for generated speech (all local models, nothing uploaded).

  SECS        ECAPA-TDNN (speechbrain, VoxCeleb) cosine between two utterances
  UTMOS       predicted MOS (UTMOS22 strong, via SpeechMOS)
  judge ASR   Whisper-large-v3-turbo, plain decode: a different, larger model than
              the pipeline's Whisper-small, so the pipeline does not grade itself
  disfluent   share of 3 s windows (hop 0.5 s) the int8 detector calls disfluent (p > 0.5)
"""

from functools import cached_property

import numpy as np
import torch

from fluency.audio import SR, vad_segments
from fluency.detect import FLUENT, Detector


class Scorer:
    def __init__(self, device=None, judge="openai/whisper-large-v3-turbo", onnx_path=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.judge_name, self.onnx_path = judge, onnx_path

    @cached_property
    def ecapa(self):
        from speechbrain.inference.speaker import EncoderClassifier

        return EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                              savedir="outputs/models/ecapa", run_opts={"device": self.device})

    @cached_property
    def utmos_model(self):
        return torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(self.device).eval()

    @cached_property
    def judge(self):
        from fluency.asr import Transcriber

        return Transcriber(self.judge_name, device=self.device, verbatim=False)

    @cached_property
    def detector(self):
        return Detector(onnx_path=self.onnx_path)

    def embed(self, wav):
        with torch.no_grad():
            e = self.ecapa.encode_batch(torch.from_numpy(wav)[None].to(self.device)).squeeze()
        return torch.nn.functional.normalize(e, dim=0).cpu().numpy()

    def secs(self, a, b):
        return float(self.embed(a) @ self.embed(b))

    def utmos(self, wav):
        with torch.no_grad():
            return float(self.utmos_model(torch.from_numpy(wav)[None].to(self.device), SR).item())

    def transcribe(self, wav):
        from fluency.asr import transcribe_segments

        segs = vad_segments(wav) or [(0.0, len(wav) / SR)]
        return " ".join(w["text"] for w in transcribe_segments(self.judge, wav, segs, verbatim=False))

    def disfluent_share(self, wav, threshold=0.5):
        _, probs = self.detector.windows(wav, hop_s=0.5)
        return float(((1 - probs[:, FLUENT]) > threshold).mean())


def wer_cer(ref, hyp):
    import jiwer

    from fluency.eval_text import norm

    r, h = norm(ref), norm(hyp) or "<empty>"
    return float(jiwer.wer(r, h)), float(jiwer.cer(r, h))


def f0_contour(wav, sr=SR):
    import librosa

    f0, voiced, _ = librosa.pyin(wav, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=160)
    return np.where(voiced, f0, np.nan)


def bootstrap(values, n_boot=1000, seed=0):
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], float)
    if v.size == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    reps = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)]
    return [float(v.mean()), *map(float, np.percentile(reps, [2.5, 97.5]))]


def paired_bootstrap(a, b, n_boot=1000, seed=0):
    """mean(b - a) with a 95% CI; pairs where either side is missing are dropped."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and not (np.isnan(x) or np.isnan(y))]
    if not pairs:
        return [float("nan")] * 3
    d = np.array([y - x for x, y in pairs])
    rng = np.random.default_rng(seed)
    reps = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return [float(d.mean()), *map(float, np.percentile(reps, [2.5, 97.5]))]
