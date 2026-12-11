"""LibriStutter helpers: locate the dataset under /kaggle/input, inventory it,
and build the held-out evaluation subset with clean reference text.

LibriStutter (Kourkounakis et al.) adds synthetic stutters to LibriSpeech audio.
Each utterance has a CSV of (word, start, end, code); inserted stutters appear
as extra rows. The intended fluent text is the original LibriSpeech transcript.

    python -m fluency.libristutter inventory --out inventory.json
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))  # override for local dry runs


def find_dirs(root=INPUT):
    ann = next(root.rglob("LibriStutter Annotations"))
    audio = next(root.rglob("LibriStutter Audio"))
    return ann, audio


def read_annotation(path):
    df = pd.read_csv(path, header=None, names=["word", "start", "end", "code"])
    df["word"] = df["word"].astype(str)
    return df


def find_transcripts(root=INPUT):
    hits = sorted(root.rglob("LibriSpeech-transcript.csv"))
    return hits[0] if hits else None


def inventory(out):
    ann_dir, audio_dir = find_dirs()
    csvs = sorted(ann_dir.rglob("*.csv"))
    audio = sorted(p for p in audio_dir.rglob("*") if p.is_file())
    rep = {"annotation_dir": str(ann_dir), "audio_dir": str(audio_dir),
           "n_csv": len(csvs), "n_audio": len(audio),
           "audio_ext": dict(Counter(p.suffix for p in audio)),
           "speakers": sorted({p.relative_to(ann_dir).parts[0] for p in csvs}, key=int)}
    import soundfile as sf
    rep["audio_info"] = [str(sf.info(str(p))) for p in audio[:2]]
    rep["readmes"] = {str(p): p.read_text(errors="ignore")[:4000]
                      for p in INPUT.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}
                      and "LibriSpeech-transcript" not in p.name}
    codes, examples, durs, ctx = Counter(), defaultdict(list), defaultdict(list), defaultdict(list)
    for p in csvs[:3000]:
        df = read_annotation(p)
        for i, r in df.iterrows():
            codes[int(r.code)] += 1
            if r.code:
                durs[int(r.code)].append(r.end - r.start)
                if len(examples[int(r.code)]) < 12:
                    examples[int(r.code)].append(r.word)
                    lo, hi = max(0, i - 2), min(len(df), i + 3)
                    if len(ctx[int(r.code)]) < 6:
                        ctx[int(r.code)].append(f"{p.stem}: " + " | ".join(
                            f"{w}({c},{e - s:.2f}s)" for w, s, e, c in df.iloc[lo:hi].itertuples(index=False)))
    rep["codes"] = {k: {"count": codes[k], "examples": examples[k], "context": ctx[k],
                        "dur_median": float(pd.Series(durs[k]).median()) if durs[k] else None}
                    for k in sorted(codes)}
    t = find_transcripts()
    if t:
        tr = pd.read_csv(t, nrows=5)
        rep["transcripts"] = {"path": str(t), "columns": list(tr.columns), "head": tr.astype(str).values.tolist()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "readmes"}, indent=1)[:6000])
    for k, v in rep["readmes"].items():
        print("README", k, v[:2000])


def gold(out):
    """Original LibriSpeech transcripts (*.trans.txt) for every LibriStutter utterance.

    The raynardj 'LibriSpeech-transcript.csv' turned out to be ASR output, not the
    corpus text (e.g. 'a golf, a society' for 'A GULF A SOCIETY'), so it cannot be
    the reference. The corpus text is upper case without punctuation; WER
    normalises case and punctuation anyway.
    """
    ann_dir, _ = find_dirs()
    want = {p.stem for p in ann_dir.rglob("*.csv")}
    rows, seen = [], set()
    for t in INPUT.rglob("*.trans.txt"):
        for line in t.read_text().splitlines():
            uid, _, text = line.partition(" ")
            if uid in want and uid not in seen:
                seen.add(uid)
                rows.append({"uid": uid, "gold": text, "source": str(t.relative_to(INPUT))})
    pd.DataFrame(rows).sort_values("uid").to_csv(out, index=False)
    print(f"gold transcripts for {len(rows)}/{len(want)} LibriStutter utterances -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["inventory", "gold"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    (inventory if a.action == "inventory" else gold)(a.out)


if __name__ == "__main__":
    main()
