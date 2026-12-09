"""Batched Whisper feature extraction on SEP-28k clips (GPU-friendly).

Same model, decoding settings and 8 features as src/cache_asr_features.py
(via asr_features.extract_asr_features), but reads pre-cut clips, batches
them through the pipeline, covers the test split too, and adds ClipId.

    python -m stutter.asr_cache --split train --batch-size 16
"""

import argparse
import time

import pandas as pd
import torch
from transformers import pipeline

from asr_features import extract_asr_features
from config import DATA_DIR, get_device
from stutter.common import ASR_FEATURE_COLUMNS, resolve_data_path
from stutter.data import ClipDataset, read_manifest

MODEL_NAME = "openai/whisper-small"
GENERATE_KWARGS = {"task": "transcribe", "language": "en", "temperature": 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    df = read_manifest(resolve_data_path(f"{args.split}_audio.csv"))
    if args.limit:
        df = df.head(args.limit)
    ds = ClipDataset(df)
    device = get_device()
    asr = pipeline(
        "automatic-speech-recognition",
        model=MODEL_NAME,
        device=device,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        model_kwargs={"attn_implementation": "eager"},  # needed for word timestamps
    )

    def inputs():
        for i in range(len(ds)):
            yield {"raw": ds.load_clip(i).numpy(), "sampling_rate": 16000}

    rows, start = [], time.time()
    results = asr(inputs(), batch_size=args.batch_size, return_timestamps="word",
                  generate_kwargs=GENERATE_KWARGS)
    for i, result in enumerate(results):
        r = df.iloc[i]
        features, details = extract_asr_features(result)
        row = {k: r[k] for k in ["Show", "EpId", "ClipId", "Start", "Stop", "majority_label"]}
        row["transcript"] = details["text"]
        row.update(dict(zip(ASR_FEATURE_COLUMNS, map(float, features))))
        rows.append(row)
        if (i + 1) % 500 == 0:
            print(f"{args.split}: {i + 1}/{len(df)} ({(i + 1) / (time.time() - start):.1f} clips/s)",
                  flush=True)

    out_dir = resolve_data_path(args.out_dir) if args.out_dir else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"asr_features_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
