"""Build the full training dataset from public sources (used by a Kaggle kernel).

1. Apple's SEP-28k label/episode CSVs (GitHub)  -> sep28k_prepare.py split
2. Published-baseline test subset               -> recover_test_subset.py
3. Hugging Face mirror (Parquet)                -> prepare_hf_mirror.py clips,
   verified against Apple's labels
4. Clips repacked as lossless FLAC in clips_flac.zip, plus manifests
5. Noise: ESC-50 folds 1-4 (training augmentation) and DEMAND channel 1
   (held-out noise for robustness tests), resampled to 16 kHz mono FLAC

    python src/build_dataset.py --out /kaggle/working/data
"""

import argparse
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import soundfile as sf

from config import DATA_DIR, PROJECT_ROOT, RAW_SEP28K_DIR

APPLE = "https://raw.githubusercontent.com/apple/ml-stuttering-events-dataset/main/"
PARQUET = ("https://huggingface.co/datasets/miosipof/sep28k_full/resolve/"
           "refs%2Fconvert%2Fparquet/default/train/{:04d}.parquet")
ESC50 = "https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip"
DEMAND = "https://zenodo.org/api/records/1227121/files/{}_16k.zip/content"
DEMAND_ENVS = ["STRAFFIC", "PCAFETER", "TBUS", "NFIELD", "DKITCHEN", "SPSQUARE"]
MANIFESTS = ["train", "val", "test", "test_1750"]


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"download {url}", flush=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def run(script, *args):
    subprocess.run([sys.executable, str(PROJECT_ROOT / "src" / script), *args], check=True)


def to_flac_bytes(data, sr):
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def resample_16k_mono(raw_bytes):
    import torch
    import torchaudio.functional as AF

    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    x = torch.from_numpy(data.mean(axis=1))
    if sr != 16000:
        x = AF.resample(x, sr, 16000)
    return x.clamp(-1, 1).numpy()


def build_noise(out, tmp):
    esc = zipfile.ZipFile(fetch(ESC50, tmp / "esc50.zip"))
    meta = pd.read_csv(io.BytesIO(esc.read("ESC-50-master/meta/esc50.csv")))
    train = meta[meta["fold"] <= 4]
    with zipfile.ZipFile(out / "noise_train_esc50.zip", "w") as z:
        for name in train["filename"]:
            audio = resample_16k_mono(esc.read(f"ESC-50-master/audio/{name}"))
            z.writestr(f"noise_train/{Path(name).with_suffix('.flac')}", to_flac_bytes(audio, 16000))
    print(f"ESC-50 folds 1-4: {len(train)} clips", flush=True)

    with zipfile.ZipFile(out / "noise_test_demand.zip", "w") as z:
        for env in DEMAND_ENVS:
            dz = zipfile.ZipFile(fetch(DEMAND.format(env), tmp / f"{env}.zip"))
            ch1 = next(n for n in dz.namelist() if n.endswith("ch01.wav"))
            audio = resample_16k_mono(dz.read(ch1))
            z.writestr(f"noise_test/{env}.flac", to_flac_bytes(audio, 16000))
    print(f"DEMAND: {len(DEMAND_ENVS)} environments", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--tmp", default=str(DATA_DIR.parent / "build_tmp"))
    parser.add_argument("--skip-noise", action="store_true")
    args = parser.parse_args()
    out, tmp = Path(args.out), Path(args.tmp)
    out.mkdir(parents=True, exist_ok=True)

    for name in ["SEP-28k_labels.csv", "SEP-28k_episodes.csv"]:
        fetch(APPLE + name, RAW_SEP28K_DIR / name)
    run("sep28k_prepare.py")
    run("recover_test_subset.py")
    for i in range(7):
        fetch(PARQUET.format(i), tmp / "parquet" / f"{i:04d}.parquet")
    run("prepare_hf_mirror.py", "--parquet-dir", str(tmp / "parquet"))

    clips = sorted((DATA_DIR / "clips").rglob("*.wav"))
    with zipfile.ZipFile(out / "clips_flac.zip", "w", compression=zipfile.ZIP_STORED) as z:
        for path in clips:
            data, sr = sf.read(path, dtype="int16")
            rel = path.relative_to(DATA_DIR).with_suffix(".flac")
            z.writestr(str(rel), to_flac_bytes(data, sr))
    for split in MANIFESTS:
        for suffix in ["", "_audio"]:
            src = DATA_DIR / f"{split}{suffix}.csv"
            if src.exists():
                (out / src.name).write_bytes(src.read_bytes())
    (out / "mirror_missing.csv").write_bytes((DATA_DIR / "mirror_missing.csv").read_bytes())
    print(f"{len(clips)} clips -> {out / 'clips_flac.zip'}", flush=True)

    if not args.skip_noise:
        build_noise(out, tmp)


if __name__ == "__main__":
    main()
