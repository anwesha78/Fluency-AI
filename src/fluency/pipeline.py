"""End-to-end analysis: audio -> VAD -> Whisper -> detector -> corrected text.

    python -m fluency.pipeline path/to/audio.wav [--mode accurate|fast] [--llm] [--out result.json]

Two ASR modes, chosen on LibriStutter dev speakers (results/phase3.md):
  accurate  plain Whisper decode -> rules gives the corrected text (best dev WER);
            a second, verbatim decode (with loop/early-stop fallback) gives the
            disfluency timeline. Two Whisper passes.
  fast      one verbatim decode feeds both. Slightly worse text (not significant on test).

Every stage is timed separately so latency can be reported per stage and as a
real-time factor (processing time / audio duration).
"""

import argparse
import json
import time
from pathlib import Path

from fluency.audio import SR, load_audio, vad_segments
from fluency.correct import correct
from fluency.detect import Detector, annotate_words, events, frame_probs


class Pipeline:
    def __init__(self, asr_model="openai/whisper-small", onnx_path=None, run_dir=None,
                 threshold=0.6, event_threshold=0.3, hop_s=0.5, mode="accurate", device=None):
        # Both thresholds were chosen on LibriStutter dev speakers: event_threshold by
        # localisation F1, threshold (detector gating of ambiguous text edits) by WER.
        from fluency.asr import Transcriber

        self.asr = Transcriber(asr_model, device=device, verbatim=True)
        self.mode = mode
        self.det = Detector(onnx_path=onnx_path, run_dir=run_dir)
        self.threshold, self.event_threshold, self.hop_s = threshold, event_threshold, hop_s

    def analyse(self, wav, llm=False, llm_hints=False):
        """llm=True: correct the text with the Groq LLM (chosen on dev, deletion-only
        projection) instead of the rules. It sends the *transcript* (not audio) to Groq,
        so it is off by default and must be enabled explicitly."""
        from fluency.asr import transcribe_segments

        t, timing = time.perf_counter(), {}

        def lap(name):
            nonlocal t
            now = time.perf_counter()
            timing[name] = round(now - t, 3)
            t = now

        dur = len(wav) / SR
        segments = vad_segments(wav)
        lap("vad")
        words = transcribe_segments(self.asr, wav, segments)
        lap("asr_verbatim")
        text_words = words
        if self.mode == "accurate":
            text_words = [dict(w) for w in transcribe_segments(self.asr, wav, segments, verbatim=False)]
            lap("asr_plain")
        starts, probs = self.det.windows(wav, hop_s=self.hop_s)
        fp = frame_probs(starts, probs, dur)
        annotate_words(words, fp)
        if text_words is not words:
            annotate_words(text_words, fp)
        evs = events(fp, self.event_threshold)
        lap("detect")
        rule = correct(text_words, threshold=self.threshold)
        lap("correct_rule")
        out = {"duration_s": round(dur, 3), "segments": segments, "words": words, "events": evs,
               "window_starts": [round(float(s), 2) for s in starts], "window_probs": probs.round(4).tolist(),
               "verbatim_text": " ".join(w["text"] for w in words),
               "asr_text": " ".join(w["text"] for w in text_words), "text_words": text_words,
               "rule": rule, "mode": self.mode}
        if llm:
            from fluency.llm_correct import llm_correct

            out["llm"] = llm_correct(text_words, hints=llm_hints, threshold=self.threshold)
            lap("correct_llm")
        out["corrected_text"] = out["llm"]["text_projected"] if llm else rule["text"]
        out["corrector"] = "llm (deletion-only)" if llm else "rules"
        timing["total"] = round(sum(timing.values()), 3)
        out["timing_s"] = timing
        out["rtf"] = round(timing["total"] / max(dur, 1e-6), 3)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--asr-model", default="openai/whisper-small")
    ap.add_argument("--mode", default="accurate", choices=["accurate", "fast"])
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = Pipeline(a.asr_model, mode=a.mode).analyse(load_audio(a.audio), llm=a.llm)
    print("verbatim :", res["verbatim_text"])
    print("rules    :", res["rule"]["text"])
    if "llm" in res:
        print("llm      :", res["llm"]["text_projected"])
    print("corrected:", res["corrected_text"], f"({res['corrector']})")
    print("events   :", res["events"])
    print("timing   :", res["timing_s"], "RTF", res["rtf"])
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
