"""Per-stage latency of the analysis pipeline on this machine (CPU by default).

    python -m fluency.latency AUDIO... [--asr-model openai/whisper-small] [--out results/x.json]

One warm-up run (model load, ONNX graph optimisation) is excluded. Reports the
median seconds per stage and the real-time factor (processing / audio length).
"""

import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np

from fluency.audio import load_audio
from fluency.pipeline import Pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--asr-model", default="openai/whisper-small")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mode", default="accurate", choices=["accurate", "fast"])
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    pipe = Pipeline(a.asr_model, device=a.device, mode=a.mode)
    wavs = [load_audio(p) for p in a.audio]
    pipe.analyse(wavs[0])  # warm-up
    runs = [pipe.analyse(w, llm=a.llm) for w in wavs]
    stages = list(runs[0]["timing_s"])
    rep = {"machine": f"{platform.machine()} {platform.processor()} {os.cpu_count()} cores",
           "asr_model": a.asr_model, "mode": a.mode, "device": a.device, "detector": pipe.det.backend,
           "n_files": len(runs), "audio_s_median": float(np.median([r["duration_s"] for r in runs])),
           "stage_s_median": {s: round(float(np.median([r["timing_s"][s] for r in runs])), 3) for s in stages},
           "rtf_median": round(float(np.median([r["rtf"] for r in runs])), 3),
           "rtf_p90": round(float(np.percentile([r["rtf"] for r in runs], 90)), 3)}
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
