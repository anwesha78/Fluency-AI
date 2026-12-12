"""Record or import the user's own voice: LOCAL ONLY.

    python -m fluency.my_voice script            # print the reading script
    python -m fluency.my_voice record [--only B03]
    python -m fluency.my_voice import --part A FILE   (or --item B03 FILE, --part C FILE ...)
    python -m fluency.my_voice check
    python -m fluency.my_voice normalise      # loudness-normalised copies (originals untouched)

Everything is written under data/my_voice/ (git-ignored). Nothing in this module
uploads anything, and kaggle/launch.py refuses any job that mentions my_voice.
The recordings are used only by the local Python 3.11 environment (envs/stage2).

Parts
  A  fluent reading, about 1.5-2 min: the voice-cloning reference pool
  B  ten sentences read with deliberate stutters (what the pipeline corrects)
  C  the same ten sentences read fluently: a same-text fluent reference for
     speaker similarity, F0 and speaking-rate comparisons
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "my_voice"
REC_SR = 48000

PASSAGE = """Every morning, the old harbour town wakes up slowly. Fishing boats drift back past the lighthouse while gulls argue over scraps on the pier. By seven o'clock the bakery on the corner has already sold its first batch of warm bread, and the smell of coffee follows people down the narrow street.

My friend Priya runs a small bookshop near the station. She says that the best customers are the ones who arrive with no plan at all. They wander between the shelves, pick up a novel about mountains or a guide to growing tomatoes, and leave an hour later with three books they never expected to buy.

Last summer we took a train along the coast to a village famous for its cliffs. The journey took just over four hours. We watched fields of yellow mustard give way to rocky hills, then to a sudden wide view of the sea. When we finally arrived, the wind was so strong that we could barely hear each other speak.

That evening we sat outside a tiny restaurant and ordered grilled fish, rice with lemon, and a sweet made from jaggery and coconut. The owner told us that his grandfather had built the place with his own hands in nineteen fifty-two. Above the door he had carved a single word: welcome.

Technology changes quickly, but some things stay the same. People still want to be heard clearly, to share a joke, to ask a question without fear of being judged. Good speech technology should make that easier for everyone, whatever their accent and however they speak."""

# (id, what to say with stutters, intended fluent text, stutter types)
# [block] = hold the next sound silently with tension for about 1-2 s (lips or tongue
# closed, no sound), then release into the word. "sss" = stretch that sound.
SENTENCES = [
    ("B01", "I w- w- w- want to book a t- t- ticket to Mumbai for Friday.",
     "I want to book a ticket to Mumbai for Friday.", "sound repetition"),
    ("B02", "My my my brother is a doctor in in Delhi.",
     "My brother is a doctor in Delhi.", "word repetition"),
    ("B03", "Can you, can you, can you send me the report by tonight?",
     "Can you send me the report by tonight?", "phrase repetition"),
    ("B04", "So, um, the meeting is, uh, moved to half past three.",
     "So the meeting is moved to half past three.", "interjection"),
    ("B05", "Ssssssometimes the bus is late, and the queue gets llllllong.",
     "Sometimes the bus is late, and the queue gets long.", "prolongation"),
    ("B06", "[block] Please [block] bring your passport tomorrow.",
     "Please bring your passport tomorrow.", "block"),
    ("B07", "The p- p- price of the, uh, the the laptop went up by twenty percent.",
     "The price of the laptop went up by twenty percent.", "sound + word repetition, interjection"),
    ("B08", "I think [block] that we should, we should leave at s- s- seven.",
     "I think that we should leave at seven.", "block, phrase + sound repetition"),
    ("B09", "Mmmmmaybe we can can meet near the library.",
     "Maybe we can meet near the library.", "prolongation, word repetition"),
    ("B10", "Uh, d- d- do you know where the, um, the station is?",
     "Do you know where the station is?", "interjection, sound + word repetition"),
]


def items():
    out = [{"id": "A01", "part": "A", "say": PASSAGE, "intended": PASSAGE, "types": "fluent"}]
    for sid, say, intended, types in SENTENCES:
        out.append({"id": sid, "part": "B", "say": say, "intended": intended, "types": types})
        out.append({"id": "C" + sid[1:], "part": "C", "say": intended, "intended": intended,
                    "types": "fluent (same text as " + sid + ")"})
    return out


def script_markdown():
    lines = ["# Recording script (your own voice)", "",
             "Read this once before recording. Your recordings stay on your Mac in `data/my_voice/`.",
             "That folder is git-ignored, and they are never uploaded to Kaggle, Groq or anywhere else.", "",
             "## Setup", "",
             "- A quiet room: no fan, AC, music or TV. Close the door. Soft furnishings help.",
             "- The MacBook's built-in mic is fine. Sit about 30–40 cm away and keep that distance.",
             "- Speak at your normal volume and pace. Don't perform; this is meant to sound like you.",
             "- Leave about 1 s of silence at the start and end of each take.",
             "- Run `python -m fluency.my_voice record`. It prompts each item: press Enter to start and",
             "  Enter to stop, then listen back and keep or redo it. You can redo any single item later",
             "  with `--only B03`.",
             "- If you'd rather record on your phone, save the files and use `python -m fluency.my_voice import`.", "",
             "## Part A: fluent reading (about 1.5–2 min, one take)", "",
             "Read naturally. Small slips are fine; just carry on, as you would in conversation.", "",
             PASSAGE, "",
             "## Part B: ten sentences with deliberate stutters", "",
             "Say exactly what is written, stutters included. Markup:",
             "",
             "- `w- w- w-`: repeat the first sound before saying the word.",
             "- `my my my`, `can you, can you`: repeat the whole word or phrase.",
             "- `um`, `uh`: say the filler.",
             "- `Ssssss`, `llllll`: stretch that sound for about 1 s.",
             "- `[block]`: hold the next sound silently, with lips or tongue closed and tension but no",
             "  sound, for about 1–2 s, then release into the word.", "",
             "| # | Say | Intended (what the corrected output should say) | Stutter types |",
             "|---|---|---|---|"]
    for sid, say, intended, types in SENTENCES:
        lines.append(f"| {sid} | {say} | {intended} | {types} |")
    lines += ["", "## Part C: the same ten sentences, read fluently", "",
              "Read each *intended* sentence above (C01 = B01's intended text, and so on) naturally,",
              "with no stutters. This gives the evaluation a fluent recording of the same words in",
              "your voice, for speaker similarity, F0 and speaking rate.", "",
              "Total: about 4 minutes of speech, 21 takes."]
    return "\n".join(lines) + "\n"


def manifest():
    m = OUT / "manifest.json"
    return json.loads(m.read_text()) if m.exists() else {}


def save_manifest(man):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


def record(only=None):
    import sounddevice as sd
    import soundfile as sf

    man = manifest()
    for it in items():
        if only and it["id"] not in only:
            continue
        while True:
            print("\n" + "=" * 70 + f"\n{it['id']} (part {it['part']}): say:\n\n{it['say']}\n")
            input("Press Enter to START recording...")
            chunks = []
            stream = sd.InputStream(samplerate=REC_SR, channels=1, dtype="float32",
                                    callback=lambda data, *_: chunks.append(data.copy()))
            with stream:
                input("Recording... press Enter to STOP.")
            wav = np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.float32)
            print(f"{len(wav) / REC_SR:.1f} s, peak {np.abs(wav).max() if len(wav) else 0:.2f}")
            sd.play(wav, REC_SR)
            sd.wait()
            if input("Keep this take? [Y/n] ").strip().lower() in ("", "y", "yes"):
                break
        path = OUT / f"{it['id']}.wav"
        OUT.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav, REC_SR)
        man[it["id"]] = {**it, "path": str(path.relative_to(ROOT)), "source": "recorded"}
        save_manifest(man)
    print(f"\nSaved to {OUT} (git-ignored, local only).")


def import_file(item_id, src):
    import soundfile as sf

    from fluency.audio import load_audio

    by_id = {it["id"]: it for it in items()}
    if item_id not in by_id:
        raise SystemExit(f"unknown item {item_id}; use A01, B01-B10, C01-C10")
    OUT.mkdir(parents=True, exist_ok=True)
    keep = OUT / "originals" / Path(src).name
    keep.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, keep)
    path = OUT / f"{item_id}.wav"
    sf.write(path, load_audio(src, sr=REC_SR // 2), REC_SR // 2)  # 24 kHz mono working copy
    man = manifest()
    man[item_id] = {**by_id[item_id], "path": str(path.relative_to(ROOT)), "source": f"imported:{keep.name}"}
    save_manifest(man)
    print(f"{item_id} <- {src}")


def check():
    """Duration, level, clipping and a rough SNR for every take."""
    import soundfile as sf

    man = manifest()
    missing = [it["id"] for it in items() if it["id"] not in man]
    print(f"{len(man)} of {len(items())} items present; missing: {missing or 'none'}")
    for k in sorted(man):
        wav, sr = sf.read(ROOT / man[k]["path"], dtype="float32")
        wav = wav if wav.ndim == 1 else wav.mean(1)
        frame = int(0.03 * sr)
        e = np.array([np.mean(wav[i:i + frame] ** 2) + 1e-12 for i in range(0, len(wav) - frame, frame)])
        snr = 10 * np.log10(np.percentile(e, 95) / np.percentile(e, 10))
        clip = float(np.mean(np.abs(wav) > 0.99))
        flag = " <- too quiet" if np.abs(wav).max() < 0.1 else (" <- clipping" if clip > 1e-4 else "")
        flag += " <- noisy room?" if snr < 25 else ""
        print(f"{k}: {len(wav) / sr:6.1f} s  peak {np.abs(wav).max():.2f}  ~SNR {snr:4.1f} dB{flag}")


NORM_DIR = OUT / "normalised"
TARGET_LUFS = -23.0  # EBU R128 broadcast loudness
PEAK_CEIL = 0.89     # about -1 dBFS


def normalise():
    """Copies of every take at -23 LUFS integrated loudness (ITU-R BS.1770), with
    gain capped so the peak stays under -1 dBFS. The originals are never modified.
    Some takes peaked at only 0.07-0.09 but had 29-58 dB SNR, so gain fixes them;
    re-recording is not needed."""
    import pyloudnorm as pyln
    import soundfile as sf

    man = manifest()
    NORM_DIR.mkdir(parents=True, exist_ok=True)
    for k in sorted(man):
        wav, sr = sf.read(ROOT / man[k]["path"], dtype="float32")
        wav = wav if wav.ndim == 1 else wav.mean(1)
        loud = pyln.Meter(sr).integrated_loudness(wav)
        gain_db = TARGET_LUFS - loud
        peak = float(np.abs(wav).max())
        gain_db = min(gain_db, 20 * np.log10(PEAK_CEIL / max(peak, 1e-9)))
        out = wav * 10 ** (gain_db / 20)
        path = NORM_DIR / f"{k}.wav"
        sf.write(path, out, sr)
        man[k]["norm_path"] = str(path.relative_to(ROOT))
        man[k]["norm"] = {"lufs_before": round(loud, 1), "gain_db": round(gain_db, 1),
                          "peak_after": round(float(np.abs(out).max()), 2)}
        print(f"{k}: {loud:6.1f} LUFS  gain {gain_db:+5.1f} dB  peak {np.abs(out).max():.2f}")
    save_manifest(man)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("script")
    r = sub.add_parser("record")
    r.add_argument("--only", nargs="+")
    i = sub.add_parser("import")
    i.add_argument("--item", required=True, help="A01, B01..B10 or C01..C10")
    i.add_argument("file")
    sub.add_parser("check")
    sub.add_parser("normalise")
    a = ap.parse_args()
    if a.cmd == "script":
        sys.stdout.write(script_markdown())
    elif a.cmd == "record":
        record(a.only)
    elif a.cmd == "import":
        import_file(a.item, a.file)
    elif a.cmd == "normalise":
        normalise()
    else:
        check()


if __name__ == "__main__":
    main()
