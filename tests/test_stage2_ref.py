import numpy as np
import pytest

stage2 = pytest.importorskip("fluency.stage2")


class FakeASR:
    def __init__(self, plain, verbatim):
        self.out = {False: plain, True: verbatim}

    def transcribe(self, wav, verbatim=None):
        return [{"text": t} for t in self.out[bool(verbatim)].split()]


def pipe(plain, verbatim):
    class P:
        asr = FakeASR(plain, verbatim)
    return P


WAV = np.zeros(stage2.REF_SR, dtype=np.float32)
STAMPS = "she's a case I should say I'm not expecting a girl said Matthew blankly it's"


def test_full_plain_transcript_is_kept():
    full = "She's a case, I should say. I'm not expecting a girl, said Matthew blankly."
    assert stage2.transcribe_ref(pipe(full, "x"), WAV, fallback=STAMPS) == full


def test_truncated_plain_tries_verbatim():
    full = "She's a case, I should say. Um, I'm not expecting a girl, said Matthew blankly."
    assert stage2.transcribe_ref(pipe("She's a case, I should say.", full), WAV, fallback=STAMPS) == full


def test_both_truncated_falls_back_to_timestamps():
    short = "She's a case, I should say."
    assert stage2.transcribe_ref(pipe(short, short), WAV, fallback=STAMPS) == STAMPS
