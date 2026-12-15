"""Stage 3: remaining automatic metrics, latency, and stress tests (public data only).

    # Kaggle GPU, with the Stage 2 run (fluency-p3-stage2c) attached:
    python -m fluency.stage3 kaggle --out-dir OUT --run-dir RUN
    # locally, on a Stage 2 output folder (e.g. the author's own voice, never uploaded):
    python -m fluency.stage3 auto --stage2-dir data/my_voice/stage2 --out data/my_voice/stage3_auto.json
    python -m fluency.stage3 latency --t4 outputs/kaggle/fluency-p3-stage2c/outputs/stage2 \
        --cpu data/my_voice/stage2 --out results/phase3_latency.json

auto      DNSMOS P.835 (SIG speech quality, BAK background noise, OVRL overall) and P.808 for
          every output, and BERTScore F1 (roberta-large, baseline-rescaled) of the judge ASR
          transcript vs the intended text.
latency   per-stage seconds and RTF from the Stage 2 runs' own timings.
stress    failure modes on the 33 LibriStutter test speakers:
            babble    other LibriSpeech talkers mixed into the stuttered input (text + detector)
                      and into the reference (cloning), at 20/10/5/0 dB
            short     reference cut to 1.5/3/5 s (cloning), and a reference pool of only
                      5/10/20 s of audio (does the picker find a fluent stretch at all?)
            blocks    1/2/4 s silent blocks (room tone) inserted at 2 word boundaries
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
from fluency.speech_metrics import bootstrap

SYSTEMS_ALL = ["input", "clean", "A_kokoro", "A_seedvc", "B1_f5", "B2_xtts"]
SNRS = [20, 10, 5, 0]
BLOCKS = [1.0, 2.0, 4.0]
REF_LENS = [1.5, 3.0, 5.0]
POOL_LENS = [5.0, 10.0, 20.0]


def _jsonl(p):
    return [json.loads(line) for line in open(p)] if Path(p).exists() else []


def _summ(rows, key, group="speaker"):
    return bootstrap([r.get(key) for r in rows], [r[group] for r in rows])


# ---------------------------------------------------------------- DNSMOS + BERTScore
class Extra:
    def __init__(self, device=None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._bs = None

    def dnsmos(self, wav):
        import torch
        from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dns

        v = dns(torch.from_numpy(wav).float(), SR, personalized=False).cpu().numpy().tolist()
        return dict(zip(["dnsmos_p808", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl"], v))

    def bertscore(self, cands, refs):
        if self._bs is None:
            from bert_score import BERTScorer

            self._bs = BERTScorer(lang="en", rescale_with_baseline=True, device=self.device)
        # Normalise both sides (case, punctuation, numbers) like WER does; otherwise the score
        # mostly measures whether the ASR output happened to be punctuated.
        from fluency.eval_text import normaliser

        n = normaliser()
        clean = lambda t: " ".join(n(t).split())
        _, _, f = self._bs.score([clean(c) or "<empty>" for c in cands], [clean(r) for r in refs])
        return f.tolist()


def rescore_bert(stage2_dir, auto_json, device=None):
    """Recompute BERTScore (normalised) from the stored transcripts; keep the DNSMOS numbers."""
    stage2_dir, auto_json = Path(stage2_dir), Path(auto_json)
    meta = {m["id"]: m for m in _jsonl(stage2_dir / "meta.jsonl")}
    summary = json.loads(auto_json.read_text())
    items_p = auto_json.with_suffix(".items.jsonl")
    items = _jsonl(items_p)
    asr = {(r["id"], r["system"]): r.get("asr", "") for r in _jsonl(stage2_dir / "scores.jsonl")}
    f = Extra(device).bertscore([asr[(r["id"], r["system"])] for r in items],
                                [meta[r["id"]]["intended"] for r in items])
    for r, v in zip(items, f):
        r["bertscore_f1_raw"], r["bertscore_f1"] = r.get("bertscore_f1"), v
    grp = "speaker" if summary["ci_unit"] == "speaker" else "id"
    for s in summary["systems"]:
        summary["systems"][s]["bertscore_f1"] = _summ([r for r in items if r["system"] == s], "bertscore_f1", grp)
    summary["bertscore_note"] = "normalised text (Whisper English normaliser) on both sides, roberta-large, rescaled"
    auto_json.write_text(json.dumps(summary, indent=1))
    items_p.write_text("".join(json.dumps(r) + "\n" for r in items))
    return summary


def auto(stage2_dir, out, device=None):
    stage2_dir = Path(stage2_dir)
    meta = {m["id"]: m for m in _jsonl(stage2_dir / "meta.jsonl")}
    scores = [r for r in _jsonl(stage2_dir / "scores.jsonl") if r["system"] in SYSTEMS_ALL]
    ex = Extra(device)
    root = str(Path(next(iter(meta.values()))["dir"]).parents[1])
    rows = []
    for r in scores:
        d = Path(meta[r["id"]]["dir"].replace(root, str(stage2_dir.resolve())))
        p = d / f"{r['system']}.wav"
        if not p.exists():
            continue
        rows.append({"id": r["id"], "speaker": r["speaker"], "system": r["system"], "asr": r.get("asr", ""),
                     "intended": meta[r["id"]]["intended"], **ex.dnsmos(load_audio(p))})
    for r, f in zip(rows, ex.bertscore([r["asr"] for r in rows], [r["intended"] for r in rows])):
        r["bertscore_f1"] = f
    keys = ["dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "dnsmos_p808", "bertscore_f1"]
    summary = {"n_items": len(meta), "n_speakers": len({m["speaker"] for m in meta.values()}),
               "ci_unit": "speaker" if len({m["speaker"] for m in meta.values()}) > 1 else "sentence",
               "systems": {}}
    grp = "speaker" if summary["ci_unit"] == "speaker" else "id"
    for s in SYSTEMS_ALL:
        rs = [r for r in rows if r["system"] == s]
        if rs:
            summary["systems"][s] = {k: _summ(rs, k, grp) for k in keys}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(summary, indent=1))
    (Path(out).with_suffix(".items.jsonl")).write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k not in ("asr", "intended")}) + "\n" for r in rows))
    return summary


# ---------------------------------------------------------------- latency
def latency(t4_dir=None, cpu_dir=None, out=None):
    res = {}
    for name, d in (("t4", t4_dir), ("mac_cpu", cpu_dir)):
        if not d:
            continue
        d = Path(d)
        meta = _jsonl(d / "meta.jsonl")
        def per_s(xs, durs):
            return float(np.median([x / max(t, 1e-6) for x, t in zip(xs, durs)]))

        durs = [m["input_s"] for m in meta]
        stages = {k: {"median_s": float(np.median([m["analysis_timing"].get(k, 0) for m in meta])),
                      "rtf": per_s([m["analysis_timing"].get(k, 0) for m in meta], durs)}
                  for k in ("vad", "asr_verbatim", "asr_plain", "detect", "correct_rule", "total")}
        synth = {}
        for s in ("A_kokoro", "A_seedvc", "B1_f5", "B2_xtts"):
            r = _jsonl(d / f"results_{s}.jsonl")
            if r:
                synth[s] = {"median_s": float(np.median([x["seconds"] for x in r])),
                            "rtf": float(np.median([x["rtf"] for x in r])),
                            "load_s": r[0].get("load_s"), "device": r[0].get("device")}
        out_s = {s: {x["id"]: x["out_s"] for x in _jsonl(d / f"results_{s}.jsonl")} for s in synth}
        e2e = {}
        for s in ("A", "B1_f5", "B2_xtts"):  # analysis + synthesis, per item, warm models
            tot = []
            for m in meta:
                syn = ["A_kokoro", "A_seedvc"] if s == "A" else [s]
                secs = [next((x["seconds"] for x in _jsonl(d / f"results_{k}.jsonl") if x["id"] == m["id"]), None)
                        for k in syn]
                if None not in secs:
                    tot.append(m["analysis_timing"]["total"] + sum(secs))
            if tot:
                e2e[s] = {"median_s": float(np.median(tot)), "p90_s": float(np.percentile(tot, 90))}
        res[name] = {"n_items": len(meta), "median_input_s": float(np.median(durs)),
                     "median_output_s": float(np.median(list(out_s.get("B1_f5", {0: 0}).values()))),
                     "analysis": stages, "synthesis": synth, "end_to_end": e2e}
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- stress helpers
def mix_at_snr(speech, noise, snr_db, rng):
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    o = rng.integers(0, len(noise) - len(speech) + 1)
    noise = noise[o:o + len(speech)]
    ps, pn = np.mean(speech ** 2), np.mean(noise ** 2) + 1e-12
    y = speech + noise * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    peak = np.max(np.abs(y))
    return (y / peak * 0.95 if peak > 0.95 else y).astype(np.float32)


def babble(paths, sr, n=5, seconds=30.0):
    out = np.zeros(int(seconds * sr), np.float32)
    for p in paths[:n]:
        w = load_audio(p, sr=sr)
        w = np.tile(w, int(np.ceil(len(out) / len(w))))[:len(out)]
        out += w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return out / n


def insert_blocks(wav, cut_s, block_s, rng, sr=SR):
    """Insert room tone (the quietest 0.2 s of the clip, tiled) at each cut point."""
    f = int(0.2 * sr)
    rms = [np.sqrt(np.mean(wav[i:i + f] ** 2)) for i in range(0, len(wav) - f, f // 2)]
    i0 = int(np.argmin(rms)) * (f // 2)
    tone = np.tile(wav[i0:i0 + f], int(np.ceil(block_s * sr / f)) + 1)[:int(block_s * sr)]
    pieces, last, spans, shift = [], 0, [], 0.0
    for c in sorted(cut_s):
        k = int(c * sr)
        pieces += [wav[last:k], tone]
        spans.append((c + shift, c + shift + block_s))
        shift += block_s
        last = k
    pieces.append(wav[last:])
    return np.concatenate(pieces).astype(np.float32), spans


def _text_scores(res, intended):
    import jiwer

    from fluency.eval_text import norm

    out = {}
    for name, text in (("plain", res["asr_text"]), ("rules", res["rule"]["text"])):
        r, h = norm(intended), norm(text) or "<empty>"
        m = jiwer.process_words(r, h)
        n = len(r.split())
        out[f"wer_{name}"] = float(m.wer)
        out[f"ins_{name}"] = m.insertions / max(n, 1)
    return out


def _span_flagged(res, spans, threshold=0.3):
    from fluency.detect import FLUENT, frame_probs

    fp = frame_probs(np.array(res["window_starts"]), np.array(res["window_probs"]), res["duration_s"])
    dis = 1 - fp[:, FLUENT]
    return [bool(dis[int(a / 0.1):max(int(a / 0.1) + 1, int(b / 0.1))].max() > threshold) for a, b in spans]


# ---------------------------------------------------------------- stress: text side
def stress_text(meta, out_dir, pipe, scorer, seed=0):
    rng = np.random.default_rng(seed)
    clean_by_spk = {}
    for m in meta:
        clean_by_spk.setdefault(m["speaker"], []).append(str(Path(m["dir"]) / "clean.wav"))
    rows = []
    for m in meta:
        wav = load_audio(Path(m["dir"]) / "input.wav")
        clean = load_audio(Path(m["dir"]) / "clean.wav")
        base = pipe.analyse(wav)
        rows.append({"id": m["id"], "speaker": m["speaker"], "cond": "none", "level": 0,
                     **_text_scores(base, m["intended"]), "disfluent_share_clean": scorer.disfluent_share(clean)})
        others = [p for s, ps in clean_by_spk.items() if s != m["speaker"] for p in ps]
        b = babble(list(rng.permutation(others)), SR)
        for snr in SNRS:
            res = pipe.analyse(mix_at_snr(wav, b, snr, rng))
            rows.append({"id": m["id"], "speaker": m["speaker"], "cond": "babble", "level": snr,
                         **_text_scores(res, m["intended"]),
                         "disfluent_share_clean": scorer.disfluent_share(mix_at_snr(clean, b, snr, rng))})
        tw = base["text_words"]
        gaps = [(tw[i]["end"] + tw[i + 1]["start"]) / 2 for i in range(len(tw) - 1)
                if 0.2 * base["duration_s"] < tw[i]["end"] < 0.8 * base["duration_s"]]
        if len(gaps) >= 2:
            cuts = sorted(rng.choice(gaps, 2, replace=False))
            for blk in BLOCKS:
                w2, spans = insert_blocks(wav, cuts, blk, rng)
                res = pipe.analyse(w2)
                fl = _span_flagged(res, spans)
                rows.append({"id": m["id"], "speaker": m["speaker"], "cond": "blocks", "level": blk,
                             **_text_scores(res, m["intended"]), "block_recall": float(np.mean(fl)),
                             "n_segments": len(res["segments"]), "n_segments_base": len(base["segments"])})
        print("stress_text", m["id"], flush=True)
    (out_dir / "stress_text.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


# ---------------------------------------------------------------- stress: cloning side
def stress_clone(meta, out_dir, pipe, scorer, seed=0, systems=("A_seedvc", "B1_f5"), snrs=(10, 0), ref_lens=REF_LENS):
    from fluency.stage2 import REF_SR, synthesize, transcribe_ref

    rng = np.random.default_rng(seed)
    first = {}
    for m in meta:
        first.setdefault(m["speaker"], m)  # one sentence per speaker
    clean_by_spk = {m["speaker"]: str(Path(m["dir"]) / "clean.wav") for m in meta}
    jobs = []
    for spk, m in first.items():
        ref = load_audio(m["ref"]["wav"], sr=REF_SR)
        variants = []
        others = [p for s, p in clean_by_spk.items() if s != spk]
        b = babble(list(rng.permutation(others)), REF_SR)
        for snr in snrs:
            variants.append(("babble_ref", snr, mix_at_snr(ref, b, snr, rng), m["ref"]["text"]))
        for L in ref_lens:
            if len(ref) / REF_SR > L + 0.5:
                cut = ref[:int(L * REF_SR)].copy()
                fade = int(0.03 * REF_SR)
                cut[-fade:] *= np.linspace(1, 0, fade)
                variants.append(("short_ref", L, cut, None))
        for cond, level, w, text in variants:
            vid = f"{m['id']}__{cond}_{level}"
            d = out_dir / "clone" / vid
            d.mkdir(parents=True, exist_ok=True)
            rp = d / "ref.wav"
            sf.write(rp, w, REF_SR)
            if text is None:
                text = transcribe_ref(pipe, w, fallback=None)
            src_k = Path(m["dir"]) / "A_kokoro.wav"
            (d / "A_kokoro.wav").write_bytes(src_k.read_bytes())
            jobs.append({**m, "id": vid, "dir": str(d), "base_id": m["id"], "cond": cond, "level": level,
                         "ref": {**m["ref"], "wav": str(rp), "text": text}})
    synthesize(jobs, out_dir / "clone", only=set(systems))
    from fluency.speech_metrics import wer_cer

    rows, ex = [], Extra()
    for j in jobs:
        d = Path(j["dir"])
        clean = load_audio(Path(clean_by_spk[j["speaker"]]))
        for s in systems:
            p = d / f"{s}.wav"
            if not p.exists():
                rows.append({"id": j["base_id"], "speaker": j["speaker"], "cond": j["cond"], "level": j["level"],
                             "system": s, "failed": True})
                continue
            w = load_audio(p)
            hyp = scorer.transcribe(w)
            rows.append({"id": j["base_id"], "speaker": j["speaker"], "cond": j["cond"], "level": j["level"],
                         "system": s, "failed": False, "secs_clean": scorer.secs(w, clean), "utmos": scorer.utmos(w),
                         "wer": wer_cer(j["intended"], hyp)[0], "dur_s": len(w) / SR, **ex.dnsmos(w)})
    (out_dir / "stress_clone.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def stress_pool(out_dir, pipe):
    """How much of a speaker's audio does the reference picker need?"""
    from fluency.reference import pick_reference
    from fluency.stage2 import REF_SR, libristutter_items

    items = {}
    for it in libristutter_items():
        items.setdefault(it["speaker"], it)
    rows = []
    for spk, it in items.items():
        pool16 = np.concatenate([load_audio(p) for p in it["pool"]])
        pool24 = np.concatenate([load_audio(p, sr=REF_SR) for p in it["pool"]])
        for L in POOL_LENS:
            w16, w24 = pool16[:int(L * SR)], pool24[:int(L * REF_SR)]
            ref = pick_reference(w24, REF_SR, pipe.analyse(w16))
            rows.append({"speaker": spk, "level": L, "found": ref is not None,
                         "ref_dur": ref["dur"] if ref else 0.0, "ref_snr": ref["snr_db"] if ref else None})
    (out_dir / "stress_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def summarise_stress(out_dir):
    out_dir = Path(out_dir)
    t, c, p = (_jsonl(out_dir / f"stress_{k}.jsonl") for k in ("text", "clone", "pool"))
    s = {"text": {}, "clone": {}, "pool": {}}
    for cond, levels in (("none", [0]), ("babble", SNRS), ("blocks", BLOCKS)):
        for lv in levels:
            rs = [r for r in t if r["cond"] == cond and r["level"] == lv]
            if rs:
                s["text"][f"{cond}_{lv}"] = {k: _summ(rs, k) for k in rs[0]
                                             if k not in ("id", "speaker", "cond", "level")}
    for r in c:
        key = f"{r['cond']}_{r['level']}__{r['system']}"
        s["clone"].setdefault(key, []).append(r)
    s["clone"] = {k: {"n": len(rs), "failed": sum(r["failed"] for r in rs),
                      **{m: _summ([r for r in rs if not r["failed"]], m)
                         for m in ("secs_clean", "utmos", "wer", "dnsmos_bak", "dnsmos_ovrl")}}
                  for k, rs in s["clone"].items()}
    for L in POOL_LENS:
        rs = [r for r in p if r["level"] == L]
        if rs:
            s["pool"][str(L)] = {"n": len(rs), "found": sum(r["found"] for r in rs),
                                 "median_ref_dur": float(np.median([r["ref_dur"] for r in rs]))}
    (out_dir / "stress_summary.json").write_text(json.dumps(s, indent=1))
    return s


# ---------------------------------------------------------------- Kaggle entry
def kaggle(out_dir, run_dir):
    from fluency.libristutter import INPUT
    from fluency.pipeline import Pipeline
    from fluency.speech_metrics import Scorer
    from fluency.stage2 import ENVS, SYNTH

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "FLUENCY_ENVS": str(ENVS), "FLUENCY_THIRD_PARTY": "/tmp/third_party",
           "SEEDVC_DIR": "/tmp/third_party/seed-vc"}
    os.environ.update(env)
    onnx_dir = Path("/tmp/fluency_onnx")
    subprocess.run([sys.executable, "-m", "stutter.export_onnx", "--run-dir", run_dir, "--out-dir", str(onnx_dir)],
                   check=True, env={**env, "FLUENCY_DEVICE": "cpu"})
    os.environ["FLUENCY_ONNX"] = str(onnx_dir / "model_int8.onnx")
    import fluency.detect as det

    det.DEFAULT_ONNX = Path(os.environ["FLUENCY_ONNX"])
    s2 = next(p.parent for p in INPUT.rglob("meta.jsonl") if p.parent.name == "stage2")
    meta = _jsonl(s2 / "meta.jsonl")
    old_root = str(Path(meta[0]["dir"]).parents[1])
    for m in meta:
        m["dir"] = m["dir"].replace(old_root, str(s2))
        m["ref"]["wav"] = m["ref"]["wav"].replace(old_root, str(s2))
    t0 = time.time()
    print("== auto metrics", flush=True)
    auto(s2, out_dir / "stage3_auto_public.json")
    print(f"   done in {time.time() - t0:.0f} s", flush=True)
    pipe, scorer = Pipeline(mode="accurate"), Scorer(onnx_path=os.environ["FLUENCY_ONNX"])
    print("== stress: pool", flush=True)
    stress_pool(out_dir, pipe)
    print("== stress: text", flush=True)
    stress_text(meta, out_dir, pipe, scorer)
    print("== envs", flush=True)
    subprocess.run(["bash", str(SYNTH / "setup_envs.sh")], check=True, env=env)
    print("== stress: clone", flush=True)
    stress_clone(meta, out_dir, pipe, scorer)
    print(json.dumps(summarise_stress(out_dir), indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["kaggle", "auto", "rescore-bert", "latency", "summarise"])
    ap.add_argument("--out-dir", default="outputs/stage3")
    ap.add_argument("--run-dir")
    ap.add_argument("--stage2-dir")
    ap.add_argument("--out")
    ap.add_argument("--t4")
    ap.add_argument("--cpu")
    ap.add_argument("--device")
    a = ap.parse_args()
    if a.action == "kaggle":
        from stutter.evaluate import find_run_dir

        kaggle(a.out_dir, str(find_run_dir(a.run_dir)))
    elif a.action == "auto":
        print(json.dumps(auto(a.stage2_dir, a.out, a.device), indent=1))
    elif a.action == "rescore-bert":
        print(json.dumps(rescore_bert(a.stage2_dir, a.out, a.device), indent=1))
    elif a.action == "latency":
        print(json.dumps(latency(a.t4, a.cpu, a.out), indent=1))
    else:
        print(json.dumps(summarise_stress(a.out_dir), indent=1))


if __name__ == "__main__":
    main()
