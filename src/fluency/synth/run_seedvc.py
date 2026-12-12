"""Option A, step 2: Seed-VC zero-shot voice conversion of the generic TTS output.

Uses third_party/seed-vc (cloned by setup_envs.sh), v1 speech model at 22.05 kHz
without F0 conditioning (that model is for singing). 30 diffusion steps: the repo
recommends 30-50 for offline quality; 10 is its real-time setting.
"""

import os
import sys
from pathlib import Path

from common import run

SEEDVC = Path(os.environ.get("SEEDVC_DIR", Path(__file__).resolve().parents[3] / "third_party" / "seed-vc"))
STEPS = int(os.environ.get("SEEDVC_STEPS", "30"))


def load(dev):
    import torch

    if dev == "mps":  # torch 2.4 (pinned by Seed-VC) has no autocast on MPS
        dev = "cpu"

    sys.path.insert(0, str(SEEDVC))
    os.chdir(SEEDVC)  # the wrapper resolves its configs relative to the repo
    if dev == "cpu":
        # The wrapper runs Whisper in fp16 and wraps inference in fp16 autocast;
        # both are very slow on CPU (667 s for 5.7 s of audio in the Mac smoke test).
        import contextlib

        torch.autocast = lambda *a, **k: contextlib.nullcontext()
    from seed_vc_wrapper import SeedVCWrapper

    w = SeedVCWrapper(device=torch.device(dev))
    if dev == "cpu":
        w.whisper_model = w.whisper_model.float()
    w.fluency_device = dev
    return w


def synth(w, job):
    gen = w.convert_voice(job["source"], job["ref_audio"], diffusion_steps=STEPS,
                          length_adjust=1.0, inference_cfg_rate=0.7, f0_condition=False,
                          auto_f0_adjust=False, pitch_shift=0, stream_output=False)
    try:  # convert_voice contains `yield`, so it is a generator even when not streaming
        while True:
            next(gen)
    except StopIteration as stop:
        return stop.value, 22050


if __name__ == "__main__":
    run(synth, load)
