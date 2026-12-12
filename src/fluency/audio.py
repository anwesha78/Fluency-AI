"""Audio loading and Silero VAD segmentation."""

from functools import lru_cache

import numpy as np

SR = 16000


def load_audio(path, sr=SR):
    """Any format librosa can read -> mono float32 at 16 kHz."""
    import librosa

    wav, _ = librosa.load(str(path), sr=sr, mono=True)
    return wav.astype(np.float32)


@lru_cache(maxsize=1)
def _vad_model():
    from silero_vad import load_silero_vad

    return load_silero_vad(onnx=True)


def vad_segments(wav, sr=SR, max_chunk_s=25.0, merge_gap_s=1.5, pad_s=0.15):
    """Speech regions from Silero VAD, merged into chunks of at most max_chunk_s.

    Gaps shorter than merge_gap_s are kept inside a chunk on purpose: a block
    (silent stutter) is a pause *inside* speech, and splitting there would hide
    it from both Whisper and the detector. Chunks stay under Whisper's 30 s window.
    Returns a list of (start_s, end_s).
    """
    import torch
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(torch.from_numpy(wav), _vad_model(), sampling_rate=sr,
                               return_seconds=True, min_silence_duration_ms=200)
    dur = len(wav) / sr
    spans = [(max(0.0, t["start"] - pad_s), min(dur, t["end"] + pad_s)) for t in ts]
    chunks = []
    for s, e in spans:
        if chunks and s - chunks[-1][1] < merge_gap_s and e - chunks[-1][0] <= max_chunk_s:
            chunks[-1] = (chunks[-1][0], e)
        else:
            chunks.append((s, e))
    # A single VAD span longer than the limit is cut into equal pieces.
    out = []
    for s, e in chunks:
        n = int(np.ceil((e - s) / max_chunk_s))
        step = (e - s) / n
        out += [(round(s + k * step, 3), round(s + (k + 1) * step, 3)) for k in range(n)]
    return out


def speech_seconds(wav, sr=SR):
    """Total voiced-speech time by Silero VAD (pauses excluded): the speaking-rate denominator."""
    import torch
    from silero_vad import get_speech_timestamps

    ts = get_speech_timestamps(torch.from_numpy(wav), _vad_model(), sampling_rate=sr, return_seconds=True)
    return float(sum(t["end"] - t["start"] for t in ts))
