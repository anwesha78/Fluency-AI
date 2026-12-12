"""Option B1: F5-TTS zero-shot voice cloning (flow matching, needs the reference transcript)."""

from common import run


def load(dev):
    from f5_tts.api import F5TTS

    return F5TTS(model="F5TTS_v1_Base", device=dev)


def synth(tts, job):
    wav, sr, _ = tts.infer(ref_file=job["ref_audio"], ref_text=job["ref_text"], gen_text=job["text"],
                           nfe_step=32, seed=0, show_info=lambda *a, **k: None)
    return wav, sr


if __name__ == "__main__":
    run(synth, load)
