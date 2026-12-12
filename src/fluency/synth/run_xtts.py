"""Option B2: XTTS-v2 zero-shot voice cloning (GPT-style codec LM; reference audio only).

Weights: tts-hub/XTTS-v2 from the Hugging Face cache (downloaded if missing).
Sampling is seeded so runs are repeatable.
"""

import os

from common import run


def load(dev):
    import torch
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    d = snapshot_download("tts-hub/XTTS-v2")
    cfg = XttsConfig()
    cfg.load_json(os.path.join(d, "config.json"))
    m = Xtts.init_from_config(cfg)
    m.load_checkpoint(cfg, checkpoint_dir=d, eval=True)
    # MPS lacks some ops XTTS uses; CPU is the reliable Mac fallback.
    m = m.to("cpu" if dev == "mps" else dev)
    m.fluency_device = "cpu" if dev == "mps" else dev
    return m


def synth(m, job):
    import torch

    torch.manual_seed(0)
    lat, spk = m.get_conditioning_latents(audio_path=[job["ref_audio"]])
    out = m.inference(job["text"], "en", lat, spk, temperature=0.65, enable_text_splitting=True)
    return out["wav"], 24000


if __name__ == "__main__":
    run(synth, load)
