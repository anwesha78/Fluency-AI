"""Generic TTS for option A (Kokoro-82M), later converted to the speaker's voice by Seed-VC.

job["voice"]: a Kokoro voice id; the orchestrator picks a female or male voice from
the reference speaker's median F0 so the voice converter does not have to cross gender.
"""

import numpy as np

from common import run


def load(dev):
    from kokoro import KPipeline

    return KPipeline(lang_code="a", device="cpu" if dev == "mps" else dev)


def synth(pipe, job):
    parts = [np.asarray(audio) for _, _, audio in pipe(job["text"], voice=job.get("voice", "af_heart"))]
    return np.concatenate(parts), 24000


if __name__ == "__main__":
    run(synth, load)
