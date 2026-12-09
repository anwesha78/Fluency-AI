"""Write kaggle/jobs/p1_round2.json for the encoder that won round 1 (on val macro F1).

Each run changes ONE thing relative to configs/phase1/ft_<encoder>.yaml, so every
comparison against ft_<encoder> isolates a single factor:

    imbalance:     weighted CE | focal loss | class-balanced sampler
    augmentation:  waveform (ESC-50 noise at 5-20 dB, speed 0.9/1.1, pitch +-1/2 st) | SpecAugment

Round 3 then combines the best imbalance fix with the best augmentation and adds ASR fusion.
Also included: the legacy weighted-HuBERT recipe (frozen encoder), which had never been evaluated,
and Whisper ASR features for fusion (batch size 1; the train split is sharded across the GPUs and
merged after `launch.py pull` with `python -m stutter.asr_cache --split train --num-shards N --merge`).

    python kaggle/jobs/make_p1_round2.py --encoder wavlm
"""
import argparse
import json
from pathlib import Path

VARIANTS = {
    "wce": ["train.loss=weighted_ce"],
    "focal": ["train.loss=focal"],
    "balanced": ["train.sampler=balanced"],
    "aug_wave": ["augment.noise_dir=noise_train"],
    "aug_spec": ["model.spec_augment.mask_time_prob=0.05",
                 "model.spec_augment.mask_feature_prob=0.0"],
}


def train_job(name, config, overrides):
    cmd = ["-m", "stutter.train", "--config", config, "--set", f"name={name}"]
    for item in overrides:
        cmd += ["--set", item]
    return {"name": name, "cmd": cmd}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True, choices=["hubert", "wavlm", "wav2vec2"])
    parser.add_argument("--asr-train-shards", type=int, default=4, help="0 = no ASR jobs")
    parser.add_argument("--out", default=str(Path(__file__).with_name("p1_round2.json")))
    args = parser.parse_args()

    config = f"configs/phase1/ft_{args.encoder}.yaml"
    jobs = [train_job(f"ft_{args.encoder}_{v}", config, o) for v, o in VARIANTS.items()]
    jobs.append(train_job("legacy_hubert_weighted", "configs/legacy/hubert_weighted.yaml",
                          ["train.num_workers=3"]))
    n = args.asr_train_shards
    if n:
        asr = ["-m", "stutter.asr_cache", "--out-dir", "{WORK}/asr"]
        jobs += [{"name": f"asr_{split}", "cmd": asr + ["--split", split]} for split in ("val", "test")]
        jobs += [{"name": f"asr_train_{k}", "cmd": asr + ["--split", "train", "--shard", str(k),
                                                         "--num-shards", str(n)]} for k in range(n)]
    Path(args.out).write_text(json.dumps(jobs, indent=1) + "\n")
    print(f"{len(jobs)} jobs -> {args.out}")


if __name__ == "__main__":
    main()
