import numpy as np
import pytest

stage3 = pytest.importorskip("fluency.stage3")


def test_mix_at_snr_hits_target():
    rng = np.random.default_rng(0)
    speech = (0.1 * np.sin(np.linspace(0, 2000, 16000))).astype(np.float32)
    noise = rng.normal(0, 1, 8000).astype(np.float32)
    for snr in (20, 10, 0):
        y = stage3.mix_at_snr(speech, noise, snr, np.random.default_rng(1))
        n = y - speech
        got = 10 * np.log10(np.mean(speech ** 2) / np.mean(n ** 2))
        assert abs(got - snr) < 0.1


def test_insert_blocks_spans_and_length():
    sr = 16000
    wav = np.ones(3 * sr, np.float32)
    wav[sr:sr + 4000] = 0.0  # quiet stretch becomes the room tone
    out, spans = stage3.insert_blocks(wav, [1.0, 2.0], 0.5, np.random.default_rng(0), sr=sr)
    assert len(out) == len(wav) + sr
    assert spans == [(1.0, 1.5), (2.5, 3.0)]
    assert np.abs(out[int(1.1 * sr):int(1.4 * sr)]).max() == 0.0
