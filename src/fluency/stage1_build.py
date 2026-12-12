"""Stage 1 evaluation data, built on Kaggle (GPU for Whisper, CPU for the int8 detector).

    python -m fluency.stage1_build asr    --out-dir OUT [--models openai/whisper-small ...]
    python -m fluency.stage1_build detect --out-dir OUT --run-dir RUN
    python -m fluency.stage1_build sep    --out-dir OUT          # real speech, SEP-28k test clips

LibriStutter subset: 50 speakers, none seen in training (the detector was trained
on SEP-28k only). Speakers are split once, by sorted id, into dev (every third
speaker: tune thresholds / prompts) and test (report). Six utterances per
speaker, drawn with a fixed seed. The reference is the original LibriSpeech
transcript, i.e. what the speaker meant to say.

Outputs are small JSONL files; only 12 test utterances are also saved as
16 kHz FLAC for local latency tests and the demo.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fluency.audio import SR
from fluency.libristutter import INPUT, find_dirs, find_transcripts, read_annotation

CODES = {1: "interjection", 2: "sound_rep", 3: "word_rep", 4: "phrase_rep", 5: "prolongation"}
PER_SPEAKER = 6
SEED = 3


def load_ls(path):
    import librosa

    wav, _ = librosa.load(str(path), sr=SR, mono=True)
    return wav.astype(np.float32)


def select_subset():
    ann_dir, audio_dir = find_dirs()
    gold = sorted(INPUT.rglob("libristutter_gold.csv"))
    if gold:  # original LibriSpeech corpus text (fluency.libristutter gold)
        g = pd.read_csv(gold[0])
        ref = dict(zip(g["uid"], g["gold"]))
    else:  # Stage 1 Kaggle run; this CSV turned out to be ASR output (see results/phase3.md)
        tr = pd.read_csv(find_transcripts())
        tr["uid"] = tr["filename"].map(lambda f: Path(f).stem)
        ref = dict(zip(tr["uid"], tr["transcript"]))
    by_spk = {}
    for p in sorted(ann_dir.rglob("*.csv")):
        by_spk.setdefault(p.relative_to(ann_dir).parts[0], []).append(p)
    speakers = sorted(by_spk, key=int)
    rng = np.random.default_rng(SEED)
    rows = []
    for k, spk in enumerate(speakers):
        cands = [p for p in by_spk[spk] if p.stem in ref]
        pick = rng.choice(len(cands), size=min(PER_SPEAKER, len(cands)), replace=False)
        for i in sorted(pick):
            p = cands[i]
            ann = read_annotation(p)
            stutters = [{"start": float(r.start), "end": float(r.end), "type": CODES.get(int(r.code), str(r.code))}
                        for r in ann.itertuples() if r.code]
            rows.append({"uid": p.stem, "speaker": spk, "split": "dev" if k % 3 == 0 else "test",
                         "audio": str(audio_dir / p.relative_to(ann_dir).with_suffix(".flac")),
                         "reference": ref[p.stem], "stutters": stutters,
                         "annot_words": " ".join(w for w in ann["word"] if w != "STUTTER")})
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_asr(out_dir, models):
    from fluency.asr import Transcriber, transcribe_segments
    from fluency.audio import vad_segments

    rows = select_subset()
    write_jsonl(out_dir / "ls_subset.jsonl", rows)
    full_counts = {}
    ann_dir, _ = find_dirs()
    for p in ann_dir.rglob("*.csv"):
        for c in read_annotation(p)["code"]:
            full_counts[int(c)] = full_counts.get(int(c), 0) + 1
    (out_dir / "ls_code_counts.json").write_text(json.dumps(full_counts))
    demo = out_dir / "audio"
    demo.mkdir(parents=True, exist_ok=True)
    import soundfile as sf

    test_rows = [r for r in rows if r["split"] == "test"]
    keep_audio = {r["uid"] for r in test_rows[::max(1, len(test_rows) // 12)][:12]}
    out = []
    transcribers = {(m, v): Transcriber(m, verbatim=v) for m in models
                    for v in ((True, False) if m == models[0] else (True,))}
    for n, r in enumerate(rows):
        wav = load_ls(r["audio"])
        if r["uid"] in keep_audio:
            sf.write(demo / f"{r['uid']}.flac", wav, SR)
        segs = vad_segments(wav)
        rec = {"uid": r["uid"], "duration_s": len(wav) / SR, "segments": segs, "asr": {}}
        for (m, v), tr in transcribers.items():
            t0 = time.time()
            words = transcribe_segments(tr, wav, segs)
            rec["asr"][f"{m.split('/')[-1]}|{'verbatim' if v else 'plain'}"] = {
                "words": words, "seconds": round(time.time() - t0, 3)}
        out.append(rec)
        if n % 25 == 0:
            print(n, len(rows), r["uid"], rec["asr"][next(iter(rec["asr"]))]["words"][:3], flush=True)
    write_jsonl(out_dir / "ls_asr.jsonl", out)


def run_detect(out_dir, run_dir, onnx_dir):
    import subprocess
    import sys

    from fluency.detect import Detector

    onnx_dir = Path(onnx_dir)
    if not (onnx_dir / "model_int8.onnx").exists():
        subprocess.check_call([sys.executable, "-m", "stutter.export_onnx", "--run-dir", run_dir,
                               "--out-dir", str(onnx_dir)], env={**__import__("os").environ,
                                                                 "FLUENCY_DEVICE": "cpu"})
    det = Detector(onnx_path=onnx_dir / "model_int8.onnx")
    out = []
    for n, r in enumerate(select_subset()):
        wav = load_ls(r["audio"])
        t0 = time.time()
        starts, probs = det.windows(wav, hop_s=0.5)
        out.append({"uid": r["uid"], "starts": np.round(starts, 3).tolist(),
                    "probs": np.round(probs, 4).tolist(), "seconds": round(time.time() - t0, 3)})
        if n % 25 == 0:
            print(n, r["uid"], out[-1]["seconds"], flush=True)
    write_jsonl(out_dir / "ls_det.jsonl", out)


def run_sep(out_dir, model, limit=None):
    """Real speech: does Whisper's text show the labelled disfluency? (SEP-28k test clips)"""
    from stutter.common import resolve_data_path
    from stutter.data import ClipDataset, read_manifest

    from fluency.asr import Transcriber

    df = read_manifest(resolve_data_path("test_audio.csv"))
    if limit:
        df = df.iloc[:limit].reset_index(drop=True)
    ds = ClipDataset(df)
    trs = {v: Transcriber(model, verbatim=v) for v in (True, False)}
    out = []
    for i in range(len(df)):
        clip, _, label = ds[i]
        wav = clip.numpy()
        row = df.iloc[i]
        rec = {"Show": str(row["Show"]), "EpId": int(row["EpId"]), "ClipId": int(row["ClipId"]),
               "label": int(label)}
        for v, tr in trs.items():
            rec["verbatim" if v else "plain"] = " ".join(w["text"] for w in tr.transcribe(wav.astype(np.float32)))
        out.append(rec)
        if i % 200 == 0:
            print(i, rec, flush=True)
    write_jsonl(out_dir / "sep_test_asr.jsonl", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["asr", "detect", "sep", "subset"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", default=["openai/whisper-small", "openai/whisper-large-v3-turbo"])
    ap.add_argument("--run-dir")
    ap.add_argument("--onnx-dir", default="/tmp/fluency_onnx")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.action == "asr":
        run_asr(out, a.models)
    elif a.action == "detect":
        run_detect(out, a.run_dir, a.onnx_dir)
    elif a.action == "sep":
        run_sep(out, a.models[0], a.limit)
    else:
        write_jsonl(out / "ls_subset.jsonl", select_subset())


if __name__ == "__main__":
    main()
