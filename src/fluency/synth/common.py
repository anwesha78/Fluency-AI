"""Job I/O shared by the synthesis runners (stdlib + numpy + soundfile only).

Job:    {"id", "text", "out", optional "ref_audio", "ref_text", "source", "voice"}
Result: {"id", "out", "seconds", "out_s", "rtf", "device", optional "error"}
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path


def device():
    import torch

    forced = os.environ.get("FLUENCY_SYNTH_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run(synth_fn, load_fn):
    """synth_fn(model, job) -> (wave np.float32, sr). Errors are recorded per job."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    import numpy as np
    import soundfile as sf

    jobs = [json.loads(line) for line in open(a.jobs)]
    dev = device()
    t0 = time.time()
    model = load_fn(dev)
    load_s = time.time() - t0
    dev = getattr(model, "fluency_device", dev)  # a runner may fall back (e.g. MPS -> CPU)
    with open(a.results, "w") as out:
        for job in jobs:
            rec = {"id": job["id"], "out": job["out"], "device": dev, "load_s": round(load_s, 2)}
            try:
                t = time.time()
                wav, sr = synth_fn(model, job)
                rec["seconds"] = round(time.time() - t, 3)
                wav = np.asarray(wav, dtype=np.float32).squeeze()
                Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
                sf.write(job["out"], wav, sr)
                rec["out_s"] = round(len(wav) / sr, 3)
                rec["rtf"] = round(rec["seconds"] / max(rec["out_s"], 1e-6), 3)
            except Exception as e:  # keep going; the failure is reported in the table
                rec["error"] = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(json.dumps(rec), flush=True)
