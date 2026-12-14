"""Stage 3 human listening test: build the static site, then score the returned ratings.

Public LibriStutter samples only. The author's own voice is never included (build refuses
any path under data/my_voice).

Design (each rater takes about 7 minutes):
  * 8 sentences from 8 test speakers (4 female and 4 male reference voices, picked at random
    with a seed among clips of 12.5 s or less).
  * MOS block: 8 trials. Each rater hears every sentence once, in one of 4 conditions
    (real speech, A, B1, B2), rotated by a 4-group Latin square, so each rater hears each
    condition twice. Rated 1-5 for naturalness and 1-5 for similarity to a 6 s reference
    clip of the same speaker (taken from a different utterance).
  * CMOS block: 6 pairs. In 3 pairs A is against B1 (F5-TTS), in 3 A is against B2
    (XTTS-v2). The rater scores -3..+3 which one sounds more natural; sides are randomised.
All clips are resampled to 16 kHz (the real recordings' rate, so bandwidth gives nothing away), loudness-matched to -23 LUFS and given random file
names. The clip-to-system key stays in outputs/listening_key.json (git-ignored) until the
test closes, because the repo is public.

    python -m fluency.listening_test build --raw outputs/listening_raw --out outputs/listening_site
    python -m fluency.listening_test score --csv ratings.csv [--csv more.csv | --txt pasted.txt]
"""

import argparse
import csv
import io
import json
import re
import secrets
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "listening_test"
KEY = ROOT / "outputs" / "listening_key.json"
CONDITIONS = ["clean", "A_seedvc", "B1_f5", "B2_xtts"]
LABEL = {"clean": "Real fluent speech", "A_seedvc": "A: Kokoro + Seed-VC", "B1_f5": "B1: F5-TTS",
         "B2_xtts": "B2: XTTS-v2"}
SR, LUFS, REF_S = 16000, -23.0, 6.0  # 16 kHz: real LibriSpeech is 16 kHz, so a bandwidth cue would reveal it
N_GROUPS = 4
FIELDS = ["rater", "group", "started", "task", "trial", "sentence", "clip", "ref", "left", "right",
          "naturalness", "similarity", "cmos_right", "plays", "ms", "headphones", "english", "device"]


def _prepare(path, trim_s=None):
    import librosa
    import pyloudnorm as pyln

    wav, _ = librosa.load(path, sr=SR, mono=True)
    if trim_s and len(wav) > trim_s * SR:  # cut at the quietest 20 ms frame between 5 and 7 s
        f = int(0.02 * SR)
        lo, hi = int((trim_s - 1) * SR), min(len(wav), int((trim_s + 1) * SR))
        e = [np.sum(wav[i:i + f] ** 2) for i in range(lo, hi - f, f // 2)]
        cut = lo + int(np.argmin(e)) * (f // 2) + f // 2
        wav = wav[:cut]
        fade = int(0.05 * SR)
        wav[-fade:] *= np.linspace(1, 0, fade)
    wav = pyln.normalize.loudness(wav, pyln.Meter(SR).integrated_loudness(wav), LUFS)
    peak = np.max(np.abs(wav))
    return wav * (0.89 / peak) if peak > 0.89 else wav


def _mp3(wav, out):
    import soundfile as sf

    tmp = out.with_suffix(".wav")
    sf.write(tmp, wav, SR)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp), "-ac", "1", "-b:a", "96k", str(out)],
                   check=True)
    tmp.unlink()


def build(raw, out, force=False):
    raw, out = Path(raw).resolve(), Path(out).resolve()
    if KEY.exists() and not force:  # a rebuild re-randomises names and would orphan collected ratings
        raise SystemExit(f"{KEY} exists; pass --force only if no ratings have been collected yet")
    if "my_voice" in str(raw):
        raise SystemExit("refusing: the listening test uses public samples only")
    sentences = sorted(p.name for p in raw.rglob("samples/*") if p.is_dir())
    assert len(sentences) == 8, sentences
    rng = np.random.default_rng(2026)
    rng.shuffle(sentences)
    refs_dir = next(raw.rglob("refs"))
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(TEMPLATE, out, ignore=shutil.ignore_patterns("*.md", "apps_script.gs"))
    (out / "audio").mkdir()
    key, clips, refs = {}, {}, {}
    for s in sentences:
        spk = s.split("-")[0]
        if spk not in refs:
            rid = "r" + secrets.token_hex(4)
            _mp3(_prepare(refs_dir / f"{spk}.wav", trim_s=REF_S), out / "audio" / f"{rid}.mp3")
            refs[spk] = rid
            key[rid] = {"kind": "ref", "speaker": spk}
        d = next(raw.rglob(f"samples/{s}"))
        for c in CONDITIONS:
            cid = "c" + secrets.token_hex(4)
            _mp3(_prepare(d / f"{c}.wav"), out / "audio" / f"{cid}.mp3")
            clips[(s, c)] = cid
            key[cid] = {"kind": "clip", "sentence": s, "condition": c}
    groups = []
    for g in range(N_GROUPS):  # Latin square: sentence i gets condition (i + g) mod 4
        mos = [{"sentence": i, "clip": clips[(s, CONDITIONS[(i + g) % 4])], "ref": refs[s.split("-")[0]]}
               for i, s in enumerate(sentences)]
        cmos = []
        for j in range(6):
            i = (j + 2 * g) % len(sentences)
            other = "B1_f5" if j < 3 else "B2_xtts"
            pair = [clips[(sentences[i], "A_seedvc")], clips[(sentences[i], other)]]
            rng.shuffle(pair)  # so the public design file doesn't reveal which clip is A
            cmos.append({"sentence": i, "a": pair[0], "b": pair[1]})
        groups.append({"mos": mos, "cmos": cmos})
    (out / "design.json").write_text(json.dumps({"version": 1, "groups": groups}))
    KEY.parent.mkdir(parents=True, exist_ok=True)
    KEY.write_text(json.dumps({"sentences": sentences, "key": key}, indent=1))
    n = len(list((out / "audio").glob("*.mp3")))
    print(f"site -> {out} ({n} clips); key -> {KEY} (do not publish until the test closes)")


# ---------------------------------------------------------------- scoring
def read_rows(csv_paths=(), txt_paths=()):
    """Rows from a Google Sheet CSV export and/or pasted 'FLUENCY-LISTENING v1' messages."""
    rows = []
    for p in csv_paths:
        rows += list(csv.DictReader(open(p, newline="")))
    for p in txt_paths:
        for block in re.split(r"FLUENCY-LISTENING v1\s*\n", Path(p).read_text())[1:]:
            lines = [ln for ln in block.strip().splitlines() if ln.count(",") >= len(FIELDS) - 1]
            rows += list(csv.DictReader(io.StringIO("\n".join(lines))))
    seen, out = set(), []
    for r in rows:  # the same session can arrive twice (sheet + message)
        k = (r["rater"], r["task"], r["trial"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def _boot(values, groups, n=2000, seed=0):
    values, groups = np.asarray(values, float), np.asarray(groups)
    u = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in u}
    rng = np.random.default_rng(seed)
    means = [values[np.concatenate([idx[g] for g in rng.choice(u, len(u))])].mean() for _ in range(n)]
    return [float(values.mean()), *map(float, np.percentile(means, [2.5, 97.5]))]


def score(rows, out=None, author=None):
    """Score all raters; if `author` is given, flag it and add a sensitivity result without that rater."""
    res = _score(rows)
    if author:
        res["includes_author"] = any(r["rater"] == author for r in rows)
        res["author_excluded"] = _score([r for r in rows if r["rater"] != author])
    if out:
        Path(out).write_text(json.dumps(res, indent=1))
    return res


def _score(rows):
    key = json.loads(KEY.read_text())["key"]
    raters = sorted({r["rater"] for r in rows})
    complete = [rt for rt in raters if sum(r["rater"] == rt for r in rows) == 14]
    res = {"n_raters": len(raters), "n_complete": len(complete), "mos": {}, "cmos": {}}
    mos = [r for r in rows if r["task"] == "mos"]
    for c in CONDITIONS:
        rs = [r for r in mos if key[r["clip"]]["condition"] == c]
        if rs:
            res["mos"][c] = {"label": LABEL[c], "n": len(rs),
                             "naturalness": _boot([float(r["naturalness"]) for r in rs], [r["rater"] for r in rs]),
                             "similarity": _boot([float(r["similarity"]) for r in rs], [r["rater"] for r in rs])}
    for other in ("B1_f5", "B2_xtts"):  # CMOS as (other - A): positive = other preferred
        vals, grp = [], []
        for r in rows:
            if r["task"] != "cmos":
                continue
            left, right = key[r["left"]]["condition"], key[r["right"]]["condition"]
            if {left, right} != {"A_seedvc", other}:
                continue
            v = float(r["cmos_right"])
            vals.append(v if right == other else -v)
            grp.append(r["rater"])
        if vals:
            res["cmos"][f"{other}_vs_A"] = {"n": len(vals), "cmos": _boot(vals, grp)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "score"])
    ap.add_argument("--raw", default="outputs/listening_raw")
    ap.add_argument("--out", default="outputs/listening_site")
    ap.add_argument("--csv", action="append", default=[])
    ap.add_argument("--txt", action="append", default=[])
    ap.add_argument("--results", default="results/phase3_listening.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--author", help="rater id of the author: kept in the main numbers, excluded in a sensitivity line")
    a = ap.parse_args()
    if a.action == "build":
        build(a.raw, a.out, a.force)
    else:
        print(json.dumps(score(read_rows(a.csv, a.txt), a.results, a.author), indent=1))


if __name__ == "__main__":
    main()
