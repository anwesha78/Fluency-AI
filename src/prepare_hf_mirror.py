"""Extract SEP-28k clips from the Hugging Face mirror and build audio manifests.

Source: https://huggingface.co/datasets/miosipof/sep28k_full (Parquet export).
Each row is one 3 s, 16 kHz mono clip with Apple's Show/EpId/ClipId/Start/Stop
and annotator vote columns, so our episode-level split (sep28k_prepare.py) maps
onto it one-to-one.

Steps
1. Verify every mirror row against Apple's SEP-28k_labels.csv (Start, Stop and
   all vote columns must match), so the mirror cannot silently change labels.
2. Write non-empty clips to <DATA_DIR>/clips/<Show>/<EpId>/<ClipId>.wav. Some
   mirror rows hold a 44-byte WAV header with no audio; they are listed in
   <DATA_DIR>/mirror_missing.csv and left out of the manifests.
3. Write <split>_audio.csv for train/val/test (and test_1750 if present):
   the rows of each split manifest whose clip exists.

Usage: python src/prepare_hf_mirror.py --parquet-dir data/hf_sep28k_full
"""

import argparse
import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf

from config import DATA_DIR, RAW_SEP28K_DIR

KEY = ["Show", "EpId", "ClipId"]
CHECK = [
    "Start", "Stop", "Unsure", "PoorAudioQuality", "Prolongation", "Block",
    "SoundRep", "WordRep", "DifficultToUnderstand", "Interjection",
    "NoStutteredWords", "NaturalPause", "Music", "NoSpeech",
]
SPLITS = ["train", "val", "test", "test_1750"]


def load_apple_labels():
    labels = pd.read_csv(RAW_SEP28K_DIR / "SEP-28k_labels.csv", skipinitialspace=True)
    labels["Show"] = labels["Show"].str.strip()
    return labels.set_index(KEY)


def extract(parquet_dir, clips_dir, apple):
    written, missing, mismatched, not_in_apple = 0, [], 0, 0
    for shard in sorted(Path(parquet_dir).glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=512):
            for row in batch.to_pylist():
                key = (row["Show"].strip(), int(row["EpId"]), int(row["ClipId"]))
                if key not in apple.index:
                    not_in_apple += 1  # FluencyBank rows: not part of SEP-28k
                    continue
                ref = apple.loc[key]
                if any(int(ref[c]) != int(row[c]) for c in CHECK):
                    mismatched += 1
                    continue
                audio = row["audio"]["bytes"]
                if audio is None or len(audio) <= 44:
                    missing.append(key)
                    continue
                info = sf.info(io.BytesIO(audio))
                if info.samplerate != 16000 or info.channels != 1 or info.frames == 0:
                    missing.append(key)
                    continue
                out = clips_dir / key[0] / str(key[1]) / f"{key[2]}.wav"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(audio)
                written += 1
        print(f"{shard.name}: written so far {written}, missing {len(missing)}")
    return written, missing, mismatched, not_in_apple


def write_manifests(clips_dir):
    for split in SPLITS:
        src = DATA_DIR / f"{split}.csv"
        if not src.exists():
            continue
        df = pd.read_csv(src)
        exists = [
            (clips_dir / str(s).strip() / str(int(e)) / f"{int(c)}.wav").exists()
            for s, e, c in zip(df["Show"], df["EpId"], df["ClipId"])
        ]
        out = df[exists]
        out.to_csv(DATA_DIR / f"{split}_audio.csv", index=False)
        print(f"{split}: {len(out)}/{len(df)} clips with audio")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet-dir", default=str(DATA_DIR.parent / "hf_sep28k_full"))
    args = parser.parse_args()

    clips_dir = DATA_DIR / "clips"
    apple = load_apple_labels()
    written, missing, mismatched, not_in_apple = extract(args.parquet_dir, clips_dir, apple)

    pd.DataFrame(missing, columns=KEY).to_csv(DATA_DIR / "mirror_missing.csv", index=False)
    print(
        f"Clips written: {written} | empty/invalid: {len(missing)} | "
        f"label mismatches vs Apple: {mismatched} | non-SEP-28k rows skipped: {not_in_apple}"
    )
    if mismatched:
        raise SystemExit("Mirror labels disagree with Apple's labels; refusing to continue.")
    write_manifests(clips_dir)


if __name__ == "__main__":
    main()
