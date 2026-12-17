"""Fluency AI live demo (Hugging Face Space, free CPU).

record/upload (<= 20 s, own voice) -> VAD -> Whisper-small (two decodes) -> WavLM stutter detector (int8 ONNX)
-> rules corrector -> XTTS-v2 speaks the corrected text in the voice of the same clip.

Privacy: nothing is written outside Gradio's temporary cache, which is emptied of files older than
10 minutes every 5 minutes (delete_cache). Transcripts and audio are never logged. No external AI
service is called: the LLM corrector is not part of this Space.
XTTS-v2 is used under the Coqui Public Model License (non-commercial).
"""

import os
import re
import tempfile
import time

os.environ.setdefault("COQUI_TOS_AGREED", "1")  # XTTS-v2 non-commercial licence, stated on the page
os.environ.setdefault("FLUENCY_ONNX", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "onnx", "model_int8.onnx"))

import gradio as gr
import numpy as np
import soundfile as sf

from fluency.audio import SR, load_audio
from fluency.pipeline import Pipeline

MAX_S = 20.5
KIND = {"Block": "block", "Interjection": "interjection", "Prolongation": "prolongation",
        "SoundRep": "sound repetition", "WordRep": "word repetition"}

PIPE = Pipeline(mode="accurate", device="cpu")


def _load_xtts():
    from huggingface_hub import snapshot_download
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    d = snapshot_download("tts-hub/XTTS-v2")
    cfg = XttsConfig()
    cfg.load_json(os.path.join(d, "config.json"))
    m = Xtts.init_from_config(cfg)
    m.load_checkpoint(cfg, checkpoint_dir=d, eval=True)
    return m.to("cpu")


XTTS = _load_xtts()


def _norm(t):
    return re.sub(r"[^a-z0-9']", "", t.lower())


def _words(res, corrected):
    """Verbatim words, marking the ones the corrector removed or changed. The type label is the
    detector's most likely stutter class for that word (a hint; the detector works on 3 s windows)."""
    import difflib

    words = res["words"]
    a = [_norm(w["text"]) for w in words]
    b = [_norm(t) for t in corrected.split()]
    removed = set()
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op in ("delete", "replace"):
            removed.update(range(i1, i2))
    out = []
    for i, w in enumerate(words):
        p = {k: v for k, v in w.get("p", {}).items() if k != "NoStutteredWords"}
        kind = KIND.get(max(p, key=p.get)) if (i in removed and p) else None
        out.append({"text": w["text"], "disfluent": i in removed, "kind": kind})
    return out


def _chunks(text, limit=230):
    """Sentences, with long ones split at commas, so each piece fits XTTS's 250-character limit (no spaCy needed)."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        while len(sent) > limit:
            cut = sent.rfind(",", 0, limit)
            cut = cut if cut > 40 else sent.rfind(" ", 0, limit)
            out.append(sent[:cut + 1].strip())
            sent = sent[cut + 1:].strip()
        if sent:
            out.append(sent)
    return out


def _speak(text, wav):
    import torch

    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:  # deleted as soon as the voice is encoded
        ref = os.path.join(tmp, "ref.wav")
        sf.write(ref, wav, SR)  # the speaker's own clip is the voice reference
        lat, spk = XTTS.get_conditioning_latents(audio_path=[ref])
    gap = np.zeros(int(0.15 * 24000), dtype=np.float32)
    parts = []
    for piece in _chunks(text):
        out = XTTS.inference(piece, "en", lat, spk, temperature=0.65, enable_text_splitting=False)
        parts += [np.asarray(out["wav"], dtype=np.float32), gap]
    return np.concatenate(parts[:-1])


def _err(msg):
    return {"stage": "error", "message": msg}, None


def run(audio_path, consent):
    """Generator: yields (status dict, audio or None) so the page can show each step."""
    if not consent:
        yield _err("Please confirm that the recording is your own voice.")
        return
    if not audio_path:
        yield _err("No audio arrived. Please record or upload a clip.")
        return
    try:
        t0 = time.time()
        wav = load_audio(audio_path)
        dur = len(wav) / SR
        if dur > MAX_S:
            yield _err(f"The clip is {dur:.0f} s long; the limit is 20 s.")
            return
        if dur < 1.0 or float(np.abs(wav).max()) < 1e-3:
            yield _err("The clip seems empty or silent.")
            return

        yield {"stage": "detect"}, None
        res = PIPE.analyse(wav)
        text = res["rule"]["text"].strip()
        words = _words(res, text)
        yield {"stage": "correct", "words": words}, None
        if not text:
            yield _err("No speech was recognised. Try speaking a little closer to the microphone.")
            return
        yield {"stage": "revoice", "words": words, "corrected": text}, None
        audio = _speak(text, wav)
        # Returned in memory: Gradio writes it into its own cache, which delete_cache empties.
        yield {"stage": "done", "words": words, "corrected": text, "seconds": round(time.time() - t0, 1)}, (24000, audio)
    except Exception as e:  # never leave the page waiting; no transcript or audio goes into the log
        print("run failed:", type(e).__name__, flush=True)
        yield _err("The server hit a problem with this clip.")


with gr.Blocks(title="Fluency AI demo", delete_cache=(300, 600)) as demo:
    gr.Markdown(
        "# Fluency AI: demo backend\n"
        "This Space powers the live demo on the Fluency AI website. Upload up to 20 seconds of **your own voice**. "
        "Audio is not stored; temporary files are deleted within 10 minutes. Non-commercial research demo (XTTS-v2)."
    )
    audio = gr.Audio(type="filepath", label="Your clip (up to 20 s)", sources=["microphone", "upload"])
    consent = gr.Checkbox(label="This is my own voice, and I agree to it being processed for this one result.")
    btn = gr.Button("Make it fluent", variant="primary")
    status = gr.JSON(label="Progress")
    result = gr.Audio(label="Fluent, in your voice", type="numpy")
    btn.click(run, [audio, consent], [status, result], api_name="run", concurrency_limit=1)

demo.queue(max_size=8)

if __name__ == "__main__":
    demo.launch()
