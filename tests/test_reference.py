"""Reference-segment selection (fluency.reference)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fluency.detect import FLUENT  # noqa: E402
from fluency.reference import pick_reference  # noqa: E402

SR = 16000


def fake(dur=20.0, disfluent=(), noisy=()):
    """Speech-like tone with pauses between 0.4 s 'words'; optional noisy span."""
    rng = np.random.default_rng(0)
    t = np.arange(int(dur * SR)) / SR
    wav = 0.3 * np.sin(2 * np.pi * 150 * t) * (np.sin(2 * np.pi * 2 * t) > -0.3) + 0.001 * rng.standard_normal(len(t))
    for a, b in noisy:
        wav[int(a * SR):int(b * SR)] += 0.2 * rng.standard_normal(int((b - a) * SR))
    words = [{"text": f"w{i}", "start": round(s, 2), "end": round(s + 0.4, 2)} for i, s in enumerate(np.arange(0.2, dur - 0.5, 0.5))]
    starts = np.arange(0, dur - 3 + 1e-9, 0.5)
    probs = np.zeros((len(starts), 6))
    probs[:, FLUENT] = 1.0
    for a, b in disfluent:
        hit = (starts + 1.5 > a) & (starts + 1.5 < b)
        probs[hit, FLUENT], probs[hit, 0] = 0.1, 0.9
    res = {"text_words": words, "words": words, "duration_s": dur,
           "window_starts": starts.tolist(), "window_probs": probs.tolist()}
    return wav.astype(np.float32), res


def test_reference_avoids_disfluent_audio():
    wav, res = fake(disfluent=[(6.0, 8.0)])
    ref = pick_reference(wav, SR, res, max_s=12)
    assert ref is not None and (ref["end"] <= 6.0 or ref["start"] >= 8.0)
    assert ref["dur"] >= 3


def test_reference_avoids_noise_and_is_capped():
    wav, res = fake(dur=30, disfluent=[(14.0, 15.5)], noisy=[(0.0, 14.0)])
    ref = pick_reference(wav, SR, res, max_s=12)
    assert ref["start"] >= 15.0 and ref["dur"] <= 12.0 + 0.3
