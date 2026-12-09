"""Whisper feature extraction on SEP-28k clips, shardable across GPUs.

Same model, decoding settings and 8 features as src/cache_asr_features.py
(via asr_features.extract_asr_features), but reads pre-cut clips, covers the
test split too, and adds ClipId.

    python -m stutter.asr_cache --split val
    python -m stutter.asr_cache --split train --shard 0 --num-shards 4   # one job per shard
    python -m stutter.asr_cache --split train --num-shards 4 --merge     # -> asr_features_train.csv

Known limitation: batched generation with word timestamps (batch_size > 1)
runs out of memory (15 GB T4 at batch 16, 20 GB MPS at batch 8) although one
clip at a time needs ~3.4 GB. The cause was not tracked down, so the default is
batch_size=1 and throughput comes from sharding across GPUs instead.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

from asr_features import extract_asr_features
from config import DATA_DIR, get_device
from stutter.common import ASR_FEATURE_COLUMNS, resolve_data_path
from stutter.data import ClipDataset, read_manifest

MODEL_NAME = "openai/whisper-small"
# A 3 s clip holds at most ~15 words (~25 tokens); the cap only truncates
# runaway repetition loops, which stuttered audio can trigger.
GENERATE_KWARGS = {"task": "transcribe", "language": "en", "temperature": 0.0,
                   "max_new_tokens": 64}


def output_path(out_dir, split, shard=None, num_shards=1):
    if num_shards > 1 and shard is not None:
        return out_dir / f"asr_features_{split}.shard{shard}of{num_shards}.csv"
    return out_dir / f"asr_features_{split}.csv"


def shard_rows(df, shard, num_shards):
    """Contiguous, disjoint shards that together cover df in order."""
    idx = np.array_split(np.arange(len(df)), num_shards)[shard]
    return df.iloc[idx]


def merge(out_dir, split, num_shards):
    parts = [pd.read_csv(output_path(out_dir, split, k, num_shards)) for k in range(num_shards)]
    merged = pd.concat(parts, ignore_index=True)
    out = output_path(out_dir, split)
    merged.to_csv(out, index=False)
    print(f"merged {num_shards} shards, {len(merged)} rows -> {out}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true", help="concatenate finished shards")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = resolve_data_path(args.out_dir) if args.out_dir else DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(out_dir, args.split, args.num_shards)
        return

    df = read_manifest(resolve_data_path(f"{args.split}_audio.csv"))
    if args.limit:
        df = df.head(args.limit)
    if args.num_shards > 1:
        if args.shard is None:
            parser.error("--shard is required with --num-shards > 1")
        df = shard_rows(df, args.shard, args.num_shards)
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

    tag = args.split if args.num_shards == 1 else f"{args.split}[{args.shard}/{args.num_shards}]"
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
            print(f"{tag}: {i + 1}/{len(df)} ({(i + 1) / (time.time() - start):.2f} clips/s)",
                  flush=True)

    out = output_path(out_dir, args.split, args.shard, args.num_shards)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{tag}: {len(rows)} rows in {(time.time() - start) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
