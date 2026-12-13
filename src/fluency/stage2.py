"""Stage 2: corrected speech in the speaker's own voice. Option A vs B.

    A   generic TTS (Kokoro-82M) -> Seed-VC voice conversion to the speaker
    B1  F5-TTS zero-shot cloning (reference audio + its transcript)
    B2  XTTS-v2 zero-shot cloning (reference audio)

    # public speakers (Kaggle GPU): LibriStutter test speakers
    python -m fluency.stage2 build --set libristutter --out-dir OUT
    # the user's own voice: LOCAL ONLY (data/my_voice, never uploaded)
    python -m fluency.stage2 build --set my_voice --out-dir data/my_voice/stage2
    python -m fluency.stage2 score --out-dir OUT

For every item: the analysis pipeline gives the corrected text; the reference is
picked automatically from the speaker's *other* audio (pool) as the longest
fluent, low-noise stretch; each system then speaks the corrected text in that
voice. Scoring compares against held-out fluent speech of the same speaker
(LibriStutter: the original LibriSpeech recording of the same sentence; my
voice: part C, the same sentence read fluently).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from fluency.audio import SR, load_audio
from fluency.reference import kokoro_voice, median_f0, pick_reference

ROOT = Path(__file__).resolve().parents[2]
SYNTH = Path(__file__).resolve().parent / "synth"
ENVS = Path(os.environ.get("FLUENCY_ENVS", ROOT / "envs"))
REF_SR = 24000
SYSTEMS = {"A_kokoro": "kokoro", "A_seedvc": "seedvc", "B1_f5": "f5", "B2_xtts": "xtts"}
LABEL = {"A_seedvc": "A: Kokoro + Seed-VC", "B1_f5": "B1: F5-TTS", "B2_xtts": "B2: XTTS-v2",
         "A_kokoro": "Kokoro only (before VC)", "input": "Original (stuttered input)",
         "clean": "Real fluent speech (same speaker)",
         "ceiling": "Same-speaker ceiling (reference vs real fluent)"}


# ---------------------------------------------------------------- item sets
def libristutter_items(per_speaker=2, min_s=6.0, max_s=25.0):
    """Test speakers only. Target = first test utterance (by id) of usable length;
    reference pool = the speaker's other subset utterances (also stuttered)."""
    from fluency.libristutter import INPUT
    from fluency.stage1_build import select_subset

    rows = [r for r in select_subset() if r["split"] == "test"]
    originals = {p.stem: p for p in INPUT.rglob("*.flac") if "train-clean-100" in str(p)
                 and "LibriStutter" not in str(p)}
    by_spk = {}
    for r in rows:
        by_spk.setdefault(r["speaker"], []).append(r)
    items = []
    for spk, rs in sorted(by_spk.items(), key=lambda kv: int(kv[0])):
        rs = sorted(rs, key=lambda r: r["uid"])
        picked = 0
        for r in rs:
            dur = sf.info(r["audio"]).duration
            if picked >= per_speaker or not (min_s <= dur <= max_s) or r["uid"] not in originals:
                continue
            items.append({"id": r["uid"], "speaker": spk, "input": r["audio"], "intended": r["reference"],
                          "clean": str(originals[r["uid"]]),
                          "pool": [x["audio"] for x in rs if x["uid"] != r["uid"]]})
            picked += 1
    return items


def my_voice_items():
    from fluency.my_voice import OUT, manifest

    man = manifest()
    missing = [k for k in ["A01"] + [f"B{i:02d}" for i in range(1, 11)] if k not in man]
    if missing:
        raise SystemExit(f"record these first (python -m fluency.my_voice record): {missing}")
    items = []
    if not all("norm_path" in v for v in man.values()):
        raise SystemExit("run `python -m fluency.my_voice normalise` first")
    path = lambda k: str(ROOT / man[k]["norm_path"])  # loudness-normalised copies  # noqa: E731
    for i in range(1, 11):
        b, c = f"B{i:02d}", f"C{i:02d}"
        items.append({"id": b, "speaker": "me", "input": path(b), "intended": man[b]["intended"],
                      "clean": path(c) if c in man else None, "pool": [path("A01")]})
    assert all(str(OUT) in it["input"] for it in items)
    return items


# ---------------------------------------------------------------- build
def choose(cands, snr_ok=20.0, margin=6.0):
    top = max(c["snr_db"] for c in cands)
    ok = [c for c in cands if c["snr_db"] >= min(snr_ok, top - margin)]
    return max(ok, key=lambda c: (c["dur"], c["snr_db"]))


def transcribe_ref(pipe, wav24, fallback=None, min_cover=0.8):
    """Transcript of the reference cut itself (F5-TTS needs it to match the audio exactly).

    F5 sets the output length from len(ref_text) vs ref duration, so a transcript that is
    too short makes it babble for a minute (speaker 103 on Kaggle: Whisper stopped after
    6 of 15 words). If the plain decode covers < min_cover of the words the pipeline's
    timestamps put in the cut, try the verbatim decode, then fall back to that text."""
    import librosa

    from fluency.correct import detokenize

    w16 = librosa.resample(wav24, orig_sr=REF_SR, target_sr=SR)
    expected = len(fallback.split()) if fallback else 0
    best = ""
    for verbatim in (False, True):
        text = detokenize([w["text"] for w in pipe.asr.transcribe(w16, verbatim=verbatim)])
        if not expected or len(text.split()) >= min_cover * expected:
            return text
        best = max(best, text, key=lambda t: len(t.split()))
    print(f"reference transcript too short ({len(best.split())}/{expected} words); using timestamp text")
    return fallback


def build(items, out_dir, text_source="rules", private=False):
    from fluency.pipeline import Pipeline

    out_dir = Path(out_dir).resolve()  # runners execute with cwd=synth/
    pipe = Pipeline(mode="accurate")
    meta, refs = [], {}
    for it in items:
        d = out_dir / "samples" / it["id"]
        d.mkdir(parents=True, exist_ok=True)
        if it["speaker"] not in refs:  # one reference per speaker, from its pool
            cands = []
            for p in it["pool"]:
                res = pipe.analyse(load_audio(p))
                c = pick_reference(load_audio(p, sr=REF_SR), REF_SR, res)
                if c:
                    cands.append({**c, "path": p})
            if not cands:
                print(f"no fluent reference for {it['speaker']}")
                refs[it["speaker"]] = None
                continue
            ref = choose(cands)
            w = load_audio(ref["path"], sr=REF_SR)[int(ref["start"] * REF_SR):int(ref["end"] * REF_SR)]
            ref_path = out_dir / "refs" / f"{it['speaker']}.wav"
            ref_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(ref_path, w, REF_SR)
            ref["f0_hz"] = median_f0(w, REF_SR)
            # F5-TTS needs the exact transcript of the reference audio. Text sliced from
            # pipeline word timestamps can miss a word that is partly inside the cut, and
            # F5 then speaks the leftover words (seen on Kaggle), so transcribe the cut itself.
            ref["text_from_words"], ref["text"] = ref["text"], transcribe_ref(pipe, w, fallback=ref["text"])
            refs[it["speaker"]] = {**ref, "wav": str(ref_path), "voice": kokoro_voice(ref["f0_hz"])}
        ref = refs[it["speaker"]]
        if ref is None:
            continue
        wav = load_audio(it["input"])
        t0 = time.time()
        res = pipe.analyse(wav)
        analysis_s = time.time() - t0
        text = res["rule"]["text"] if text_source == "rules" else res["asr_text"]
        sf.write(d / "input.wav", wav, SR)
        if it.get("clean"):
            sf.write(d / "clean.wav", load_audio(it["clean"]), SR)
        meta.append({"id": it["id"], "speaker": it["speaker"], "intended": it["intended"], "target": text,
                     "verbatim": res["verbatim_text"], "asr_text": res["asr_text"], "events": res["events"],
                     "analysis_s": round(analysis_s, 3), "analysis_timing": res["timing_s"],
                     "input_s": res["duration_s"], "ref": {k: v for k, v in ref.items() if k != "path"},
                     "ref_source": Path(ref["path"]).name, "dir": str(d)})
        print(it["id"], "| target:", text[:100], "| ref", ref["dur"], "s", ref["snr_db"], "dB", flush=True)
    (out_dir / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    synthesize(meta, out_dir)


def synthesize(meta, out_dir, only=None):
    out_dir = Path(out_dir).resolve()
    jobs = {s: [] for s in SYSTEMS}
    for m in meta:
        d, r = Path(m["dir"]), m["ref"]
        base = {"id": m["id"], "text": m["target"], "ref_audio": r["wav"], "ref_text": r["text"]}
        jobs["A_kokoro"].append({**base, "out": str(d / "A_kokoro.wav"), "voice": r["voice"]})
        jobs["A_seedvc"].append({**base, "out": str(d / "A_seedvc.wav"), "source": str(d / "A_kokoro.wav")})
        jobs["B1_f5"].append({**base, "out": str(d / "B1_f5.wav")})
        jobs["B2_xtts"].append({**base, "out": str(d / "B2_xtts.wav")})
    for system, env in SYSTEMS.items():  # Kokoro must run before Seed-VC
        if only and system not in only:
            continue
        jf, rf = Path(out_dir) / f"jobs_{system}.jsonl", Path(out_dir) / f"results_{system}.jsonl"
        jf.write_text("".join(json.dumps(j) + "\n" for j in jobs[system]))
        py = ENVS / env / "bin" / "python"
        print(f"== {system} ({py})", flush=True)
        t0 = time.time()
        subprocess.run([str(py), str(SYNTH / f"run_{env}.py"), "--jobs", str(jf), "--results", str(rf)],
                       check=False, cwd=SYNTH)
        print(f"== {system} done in {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- score
def score(out_dir, device=None):
    from fluency.speech_metrics import Scorer, bootstrap, paired_bootstrap, prosody, wer_cer

    out_dir = Path(out_dir)
    meta = [json.loads(line) for line in open(out_dir / "meta.jsonl")]
    timing = {}
    for s in SYSTEMS:
        f = out_dir / f"results_{s}.jsonl"
        timing[s] = {r["id"]: r for r in map(json.loads, open(f))} if f.exists() else {}
    sc = Scorer(device=device, onnx_path=os.environ.get("FLUENCY_ONNX"))
    rows = []
    for m in meta:
        d = Path(m["dir"])
        clean = load_audio(d / "clean.wav") if (d / "clean.wav").exists() else None
        ref = load_audio(m["ref"]["wav"])
        for name in ["input", "clean", *SYSTEMS]:
            p = d / f"{name}.wav"
            if not p.exists():
                rows.append({"id": m["id"], "system": name, "missing": True})
                continue
            w = load_audio(p)
            hyp = sc.transcribe(w)
            target = m["intended"] if name in ("input", "clean") else m["target"]
            wer, cer = wer_cer(target, hyp)
            wer_int, _ = wer_cer(m["intended"], hyp)
            rec = {"id": m["id"], "speaker": m["speaker"], "system": name, "dur_s": len(w) / SR,
                   "utmos": sc.utmos(w), "wer": wer, "cer": cer, "wer_vs_intended": wer_int,
                   "secs_clean": sc.secs(w, clean) if clean is not None and name != "clean" else None,
                   "secs_ref": sc.secs(w, ref), "disfluent_share": sc.disfluent_share(w), "asr": hyp}
            if clean is not None and name != "clean":
                rec.update(prosody(w, clean, len(m["intended"].split())))
            t = timing.get(name, {}).get(m["id"])
            if t and "seconds" in t:
                rec["synth_s"] = t["seconds"]
                if name == "A_seedvc":  # option A = TTS + VC
                    rec["synth_s"] += timing["A_kokoro"].get(m["id"], {}).get("seconds", 0)
                rec["rtf"] = rec["synth_s"] / max(rec["dur_s"], 1e-6)
            rows.append(rec)
        if clean is not None:  # two different genuine recordings of the speaker: the realistic ceiling
            rows.append({"id": m["id"], "speaker": m["speaker"], "system": "ceiling",
                         "secs_clean": sc.secs(ref, clean)})
        print(m["id"], {r["system"]: round(r.get("secs_clean") or 0, 3) for r in rows if r["id"] == m["id"]},
              flush=True)
    (out_dir / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {"n_items": len(meta), "n_speakers": len({m["speaker"] for m in meta}), "systems": {}}
    metrics = ["secs_clean", "utmos", "wer", "cer", "wer_vs_intended", "disfluent_share", "rtf", "dur_s",
               "f0_rmse_cents", "f0_shift_st", "rate_ratio"]
    names = ["input", "clean", "ceiling", *SYSTEMS]
    by = {s: {r["id"]: r for r in rows if r["system"] == s and not r.get("missing")} for s in names}
    ids = [m["id"] for m in meta]
    # CIs resample speakers; with a single speaker (own-voice case study) resample sentences.
    one = len({m["speaker"] for m in meta}) == 1
    spk = {m["id"]: (m["id"] if one else m["speaker"]) for m in meta}
    summary["ci_unit"] = "sentence" if one else "speaker"
    for s, recs in by.items():
        have = [i for i in ids if i in recs]
        summary["systems"][s] = {"label": LABEL[s], "n": len(recs), **{
            k: bootstrap([recs[i].get(k) for i in have], [spk[i] for i in have]) for k in metrics}}
    summary["delta_vs_A"] = {
        s: {k: paired_bootstrap([by["A_seedvc"].get(i, {}).get(k) for i in ids], [by[s].get(i, {}).get(k) for i in ids],
                                [spk[i] for i in ids])
            for k in ["secs_clean", "utmos", "wer", "cer", "wer_vs_intended", "disfluent_share", "rtf",
                      "f0_rmse_cents", "rate_ratio"]} for s in ("B1_f5", "B2_xtts")}
    summary["failures"] = {s: [r["id"] for r in rows if r["system"] == s and r.get("missing")] for s in SYSTEMS}
    summary["reference"] = {"dur_s": bootstrap([m["ref"]["dur"] for m in meta]),
                            "snr_db": bootstrap([m["ref"]["snr_db"] for m in meta])}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["systems"], indent=1)[:4000])


def kaggle(out_dir, run_dir, limit=None):
    """Whole public run on a Kaggle GPU: envs, int8 detector export, build, score."""
    env = {**os.environ, "FLUENCY_ENVS": str(ENVS), "FLUENCY_THIRD_PARTY": "/tmp/third_party",
           "SEEDVC_DIR": "/tmp/third_party/seed-vc"}
    os.environ.update(env)
    t0 = time.time()
    subprocess.run(["bash", str(SYNTH / "setup_envs.sh")], check=True, env=env)
    print(f"envs ready in {time.time() - t0:.0f} s", flush=True)
    onnx_dir = Path("/tmp/fluency_onnx")
    if not (onnx_dir / "model_int8.onnx").exists():
        subprocess.run([sys.executable, "-m", "stutter.export_onnx", "--run-dir", run_dir, "--out-dir", str(onnx_dir)],
                       check=True, env={**env, "FLUENCY_DEVICE": "cpu"})
    os.environ["FLUENCY_ONNX"] = str(onnx_dir / "model_int8.onnx")
    import fluency.detect as det

    det.DEFAULT_ONNX = Path(os.environ["FLUENCY_ONNX"])
    items = libristutter_items()
    build(items[:limit] if limit else items, out_dir)
    score(out_dir)


def refix_f5(out_dir):
    """Kaggle: reuse the attached Stage 2 run, re-transcribe each reference from its own
    audio, regenerate only F5-TTS, and re-score everything."""
    import shutil

    from fluency.asr import Transcriber
    from fluency.libristutter import INPUT

    src = next(p.parent for p in INPUT.rglob("meta.jsonl") if p.parent.name == "stage2")
    out_dir = Path(out_dir)
    shutil.copytree(src, out_dir, dirs_exist_ok=True)
    env = {**os.environ, "FLUENCY_ENVS": str(ENVS), "FLUENCY_THIRD_PARTY": "/tmp/third_party"}
    os.environ.update(env)
    subprocess.run(["bash", str(SYNTH / "setup_envs.sh")], check=True, env=env)
    tr = Transcriber("openai/whisper-small", verbatim=False)

    class P:  # transcribe_ref only needs pipe.asr
        asr = tr
    meta = [json.loads(line) for line in open(out_dir / "meta.jsonl")]
    old_root = str(Path(meta[0]["dir"]).parents[1])
    fixed = {}  # speaker -> new reference text, only where the transcript guard changes it
    for m in meta:
        m["dir"] = m["dir"].replace(old_root, str(out_dir))
        m["ref"]["wav"] = m["ref"]["wav"].replace(old_root, str(out_dir))
        m["ref"].setdefault("text_from_words", m["ref"]["text"])
        if m["speaker"] not in fixed:
            new = transcribe_ref(P, load_audio(m["ref"]["wav"], sr=REF_SR), fallback=m["ref"]["text_from_words"])
            fixed[m["speaker"]] = new if new != m["ref"]["text"] else None
        if fixed[m["speaker"]]:
            m["ref"]["text_v1"], m["ref"]["text"] = m["ref"]["text"], fixed[m["speaker"]]
    (out_dir / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in meta))
    redo = [m for m in meta if fixed[m["speaker"]]]
    print(f"F5 refix: {len(redo)} items from speakers {sorted(k for k, v in fixed.items() if v)}", flush=True)
    rf = out_dir / "results_B1_f5.jsonl"
    old = [json.loads(line) for line in open(rf)] if rf.exists() else []
    if redo:
        rf.rename(rf.with_suffix(".v1.jsonl"))
        synthesize(redo, out_dir, only={"B1_f5"})
        ids = {m["id"] for m in redo}
        new_rows = [json.loads(line) for line in open(rf)] if rf.exists() else []
        rf.write_text("".join(json.dumps(r) + "\n" for r in [*(r for r in old if r["id"] not in ids), *new_rows]))
    from stutter.evaluate import find_run_dir

    onnx_dir = Path("/tmp/fluency_onnx")
    subprocess.run([sys.executable, "-m", "stutter.export_onnx", "--run-dir",
                    str(find_run_dir(str(INPUT) + "/**/outputs/r3_wavlm_s42")), "--out-dir", str(onnx_dir)],
                   check=True, env={**env, "FLUENCY_DEVICE": "cpu"})
    os.environ["FLUENCY_ONNX"] = str(onnx_dir / "model_int8.onnx")
    score(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "synth", "score", "kaggle", "refix-f5"])
    ap.add_argument("--run-dir", help="kaggle: detector checkpoint run dir")
    ap.add_argument("--set", choices=["libristutter", "my_voice"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device")
    a = ap.parse_args()
    if a.action == "build":
        items = libristutter_items() if a.set == "libristutter" else my_voice_items()
        build(items[:a.limit] if a.limit else items, a.out_dir, private=a.set == "my_voice")
    elif a.action == "synth":
        meta = [json.loads(line) for line in open(Path(a.out_dir) / "meta.jsonl")]
        synthesize(meta, a.out_dir)
    elif a.action == "refix-f5":
        refix_f5(a.out_dir)
    elif a.action == "kaggle":
        from stutter.evaluate import find_run_dir

        kaggle(a.out_dir, str(find_run_dir(a.run_dir)), a.limit)
    else:
        score(a.out_dir, a.device)


if __name__ == "__main__":
    main()
