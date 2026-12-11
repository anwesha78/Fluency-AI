"""Whisper transcription with word timestamps, kept verbatim.

Whisper is trained on cleaned-up transcripts, so by default it silently drops
fillers and repetitions - exactly the events we need to see. Two counter-measures:
  1. a disfluent text prompt (prompt_ids), which conditions the decoder to keep
     "um", "uh" and repeats verbatim;
  2. no text normalisation: words are stored exactly as Whisper emits them.
Whether the prompt actually helps is measured in eval_text (verbatim vs plain).
"""

import gzip
import re
from functools import lru_cache

import numpy as np

from fluency.audio import SR

VERBATIM_PROMPT = ("Umm, so I- I- I was, uh, th- thinking that, um, we we could, like, "
                   "go- go to the, uh, the p- park.")


def decode_failed(words, chunk_start, chunk_end):
    """Did a (verbatim-prompted) decode break? Returns a reason or "".

    Seen on LibriStutter dev: the disfluent prompt sometimes sends Whisper into a
    repetition loop ("thick- thick- thick- ..." until the token limit) or makes it
    stop after one filler ("Uh,"), losing the rest of the sentence. Same idea as
    Whisper's own compression-ratio / fallback check, plus a coverage test.
    """
    dur = chunk_end - chunk_start
    if not words:
        return "empty" if dur >= 1.5 else ""
    norm = [re.sub(r"[^\w']", "", w["text"].lower()) for w in words]
    run = best = 1
    for a, b in zip(norm, norm[1:]):
        run = run + 1 if a == b and a else 1
        best = max(best, run)
    if best >= 6:
        return "loop"
    text = " ".join(w["text"] for w in words)
    if len(text) > 60 and len(text) / len(gzip.compress(text.encode())) > 2.4:
        return "compression"
    if dur >= 5 and words[-1]["end"] < chunk_end - 3.0:
        return "early_stop"
    if dur >= 4 and len(words) / dur < 0.8:
        return "too_few_words"
    return ""


@lru_cache(maxsize=2)
def _load(model_name, device):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()
    return proc, model


class Transcriber:
    def __init__(self, model_name="openai/whisper-small", device=None, verbatim=True):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.verbatim = verbatim
        self.proc, self.model = _load(model_name, self.device)
        self.fallbacks = 0

    def transcribe(self, wav, offset_s=0.0, verbatim=None):
        """One chunk (<= 30 s) -> list of {"text", "start", "end"} in absolute seconds.

        A verbatim decode that fails decode_failed() is redone without the prompt;
        self.fallbacks counts how often that happens."""
        verbatim = self.verbatim if verbatim is None else verbatim
        words = self._decode(wav, offset_s, verbatim)
        if verbatim and decode_failed(words, offset_s, offset_s + len(wav) / SR):
            self.fallbacks += 1
            words = self._decode(wav, offset_s, False)
        return words

    def _decode(self, wav, offset_s, verbatim):
        import torch

        feats = self.proc(wav, sampling_rate=SR, return_tensors="pt").input_features
        feats = feats.to(self.device, self.model.dtype)
        kw = dict(language="en", task="transcribe", return_token_timestamps=True,
                  return_dict_in_generate=True, max_new_tokens=220)
        prompt_len = 0
        if verbatim:
            prompt = self.proc.get_prompt_ids(VERBATIM_PROMPT, return_tensors="pt").to(self.device)
            kw["prompt_ids"] = prompt
            prompt_len = len(prompt)
        with torch.no_grad():
            out = self.model.generate(feats, **kw)
        seq = out["sequences"][0].tolist()
        times = out["token_timestamps"][0].tolist()
        # Some transformers versions return the prompt in the sequence; drop it.
        if verbatim and seq[:prompt_len] == kw["prompt_ids"].tolist():
            seq, times = seq[prompt_len:], times[prompt_len:]
        return self._words(seq, times, offset_s, len(wav) / SR)

    def _words(self, seq, times, offset_s, dur):
        tok = self.proc.tokenizer
        special = set(tok.all_special_ids)
        eot = tok.convert_tokens_to_ids("<|endoftext|>")
        if eot in seq:
            cut = seq.index(eot)
            seq, times = seq[:cut], times[:cut]
        # The token timestamp marks the token's end; a word spans from the end of the
        # previous token to the end of its last token. New words begin with a space.
        words, prev_t = [], 0.0
        for i, (t_id, t_end) in enumerate(zip(seq, times)):
            if t_id in special or t_id >= eot:
                prev_t = t_end
                continue
            piece = tok.decode([t_id])
            if piece.startswith(" ") or not words:
                words.append({"text": piece.strip(), "start": prev_t, "end": t_end})
            else:
                words[-1]["text"] += piece
                words[-1]["end"] = t_end
            prev_t = t_end
        out = []
        for w in words:
            if not w["text"]:
                continue
            s, e = min(w["start"], dur), min(max(w["end"], w["start"]), dur)
            out.append({"text": w["text"], "start": round(offset_s + s, 3), "end": round(offset_s + e, 3)})
        return out


def transcribe_segments(transcriber, wav, segments, verbatim=None):
    words = []
    for s, e in segments:
        chunk = wav[int(s * SR):int(e * SR)]
        if len(chunk) < 0.3 * SR:
            continue
        words += transcriber.transcribe(np.asarray(chunk, dtype=np.float32), offset_s=s, verbatim=verbatim)
    return words
