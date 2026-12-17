"""Static audio for the website's Samples gallery. Public LibriStutter material only.

    python -m fluency.gallery hard     # local: insert silent blocks into one public clip, run the pipeline + 3 systems
    python -m fluency.gallery encode   # mp3s + measurements -> site/public/samples/

Inputs come from the Stage 2 Kaggle run (`outputs/gallery/raw`, downloaded with a file pattern) and the
LibriStutter annotation CSVs (`outputs/gallery/ann`). The listening-test speakers are excluded while the
test is live, and the author's own recordings are never read here.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from fluency.audio import SR, load_audio
from fluency.stage2 import synthesize
from fluency.stage3 import insert_blocks

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "outputs" / "gallery"
RAW = G / "raw" / "outputs" / "stage2"
META = ROOT / "outputs" / "kaggle" / "fluency-p3-stage2c" / "outputs" / "stage2" / "meta.jsonl"
SITE = ROOT / "site" / "public" / "samples"
LISTENING_SPEAKERS = {"2989", "625", "1963", "1743", "3240", "1334", "7780", "8238"}
CARDS = ["6925-80680-0013", "7517-100429-0013", "6000-55211-0006", "4830-25898-0013"]
HARD = "1088-129236-0029"
HARD_CUTS = ["nature", "gentle"]  # blocks go just before these words (mid-sentence, 20-80% of the clip)
BLOCK_S = 2.0
SYSTEMS = ["B1_f5", "A_seedvc", "B2_xtts"]


def _meta():
    return {json.loads(line)["id"]: json.loads(line) for line in open(META)}


def _ann(uid):
    return list(csv.reader(open(next(G.glob(f"ann/**/{uid}.csv")))))


def hard():
    """Two 2 s silent blocks in a public clip, then the same pipeline and systems as Stage 2 (on this Mac)."""
    from fluency.pipeline import Pipeline

    assert HARD.split("-")[0] not in LISTENING_SPEAKERS
    m = _meta()[HARD]
    out = G / "hard"
    d = out / "samples" / HARD
    d.mkdir(parents=True, exist_ok=True)
    wav = load_audio(RAW / "samples" / HARD / "input.wav")
    words = [r for r in _ann(HARD) if r[3] == "0"]
    cuts = [float(next(r for r in words if r[0].lower() == w)[1]) for w in HARD_CUTS]
    blocked, spans = insert_blocks(wav, cuts, BLOCK_S, np.random.default_rng(0))
    sf.write(d / "input.wav", blocked, SR)

    res = Pipeline(mode="accurate").analyse(blocked)
    from fluency.detect import FLUENT, frame_probs

    fp = frame_probs(np.array(res["window_starts"]), np.array(res["window_probs"]), res["duration_s"])
    dis = 1 - fp[:, FLUENT]  # 0.1 s frames, as in the Stage 3 stress test
    flagged = [round(float(np.mean(dis[int(a / 0.1):int(b / 0.1)] > 0.3)), 2) for a, b in spans]
    ref = {**m["ref"], "wav": str(RAW / "refs" / f"{m['speaker']}.wav")}
    meta = [{"id": HARD, "speaker": m["speaker"], "intended": m["intended"], "target": res["rule"]["text"],
             "verbatim": res["verbatim_text"], "asr_text": res["asr_text"], "events": res["events"],
             "input_s": res["duration_s"], "ref": ref, "dir": str(d),
             "blocks": [{"start": round(a, 2), "end": round(b, 2)} for a, b in spans], "block_flagged": flagged}]
    (out / "meta.jsonl").write_text(json.dumps(meta[0]) + "\n")
    synthesize(meta, out)
    print(json.dumps({k: meta[0][k] for k in ("target", "verbatim", "events", "blocks", "block_flagged")}, indent=1))


def _mp3(src, dst):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "24000",
                    "-af", "loudnorm=I=-20:TP=-1.5", "-b:a", "48k", str(dst)], check=True)


def _peaks(path, n=120):
    """Normalised peak envelope for drawing a thin static waveform in the browser."""
    w = load_audio(path)
    chunks = np.array_split(np.abs(w), n)
    p = np.array([c.max() if len(c) else 0.0 for c in chunks])
    return [round(float(x), 3) for x in p / (p.max() or 1)]


def encode():
    SITE.mkdir(parents=True, exist_ok=True)
    meta = _meta()
    hard_meta = json.loads((G / "hard" / "meta.jsonl").read_text())
    out = {}
    for uid in CARDS + [HARD]:
        assert uid.split("-")[0] not in LISTENING_SPEAKERS
        base = (G / "hard" / "samples" / uid) if uid == HARD else (RAW / "samples" / uid)
        m = hard_meta if uid == HARD else meta[uid]
        clips = {}
        for name in ["input"] + SYSTEMS:
            src = base / f"{name}.wav"
            if not src.exists():
                print("missing", src)
                continue
            dst = SITE / f"{uid}_{name}.mp3"
            _mp3(src, dst)
            clips[name] = {"src": f"/samples/{dst.name}", "dur": round(len(load_audio(src)) / SR, 1),
                           "peaks": _peaks(src)}
        out[uid] = {"speaker": m["speaker"], "target": m["target"], "verbatim": m["verbatim"],
                    "clips": clips, **({"blocks": m["blocks"], "block_flagged": m["block_flagged"]} if uid == HARD else {})}
    (SITE / "samples.json").write_text(json.dumps(out, indent=1))
    kb = sum(p.stat().st_size for p in SITE.glob("*.mp3")) / 1024
    print(f"{len(out)} samples, {kb:.0f} KB of mp3 -> {SITE}")


def site_data():
    """The website's numbers, read from the committed results files (never typed in by hand)."""
    r = ROOT / "results"
    s1 = json.loads((r / "phase3_stage1.json").read_text())["test"]["text"]
    s2 = json.loads((r / "phase3_stage2_public.json").read_text())
    lat = json.loads((r / "phase3_latency.json").read_text())["t4"]["end_to_end"]
    st = json.loads((r / "phase3_stage3_stress.json").read_text())["text"]
    pct = lambda v: [round(x * 100, 1) for x in v]  # noqa: E731
    sy = s2["systems"]
    sys_row = lambda k: {m: (pct(sy[k][m]) if m in ("wer_vs_intended", "disfluent_share") else [round(x, 3) for x in sy[k][m]])  # noqa: E731
                         for m in ("secs_clean", "utmos", "wer_vs_intended", "disfluent_share", "rtf")
                         if m in sy[k] and not np.isnan(sy[k][m][0])}
    out = {
        "n_speakers": s2["n_speakers"], "n_items": s2["n_items"],
        "stage1": {"whisper": pct(s1["whisper-small plain: no correction"]["wer"]),
                   "rules": pct(s1["whisper-small plain: rules"]["wer"]),
                   "llm": pct(s1["whisper-small plain: LLM (deletion-only)"]["wer"])},
        "stage2": {k: sys_row(k) for k in ("input", "clean", "A_seedvc", "B1_f5", "B2_xtts")},
        "ceiling": round(sy["ceiling"]["secs_clean"][0], 3),
        # results/phase1.md, headline table (SEP-28k test, 2,441 clips): fine-tuned WavLM vs reproduced baseline
        "detector": {"macro_f1": [63.42, 59.1, 66.7], "baseline": 43.12},
        "latency_t4": {k: round(v["median_s"], 1) for k, v in lat.items()},
        "babble0_wer": round(st["babble_0"]["wer_rules"][0] * 100, 1),
        "block_recall": round(st["blocks_2.0"]["block_recall"][0] * 100),
        "block_wer": [round(st["none_0"]["wer_plain"][0] * 100, 1), round(st["blocks_2.0"]["wer_plain"][0] * 100, 1)],
    }
    d = sy["input"]["disfluent_share"][0], sy["B1_f5"]["disfluent_share"][0]
    out["reduction_pct"] = round((1 - d[1] / d[0]) * 100)
    dst = ROOT / "site" / "src" / "content" / "results.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["hard", "encode", "site-data"])
    a = ap.parse_args()
    {"hard": hard, "encode": encode, "site-data": site_data}[a.action]()


if __name__ == "__main__":
    main()
