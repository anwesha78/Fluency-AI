"""Robustness to unseen noise: evaluate a run on the test set mixed with DEMAND noise.

Each clip gets one DEMAND environment and one noise segment chosen from
(seed, clip index) only, so it is identical at every SNR and for every model: the
comparison across SNRs and models is paired. DEMAND is never used in training
(augmentation used ESC-50 folds 1-4).

    python -m stutter.noisy_eval --run-dir outputs/final --snr 20 10 5 0 \
        --noise-dir noise_test --out-dir outputs/final_noisy
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF
from torch.utils.data import DataLoader, Dataset

import audio_io
from config import get_device
from stutter.augment import mix_at_snr
from stutter.common import load_asr_features, resolve_data_path
from stutter.data import CLIP_SAMPLES, LABELS, SAMPLE_RATE, ClipDataset, read_manifest
from stutter.evaluate import KEY_COLUMNS, find_run_dir, load_run
from stutter.metrics import bootstrap_ci, classification_metrics, macro_f1
from stutter.train import predict


def load_noises(noise_dir):
    noises = {}
    for f in sorted(Path(noise_dir).rglob("*")):
        if f.suffix in {".wav", ".flac"}:
            wave, sr = audio_io.load(f)
            wave = wave.mean(dim=0)
            noises[f.stem] = AF.resample(wave, sr, SAMPLE_RATE) if sr != SAMPLE_RATE else wave
    if not noises:
        raise FileNotFoundError(f"no noise files in {noise_dir}")
    return noises


def noise_plan(n_clips, noises, seed=0):
    """(environment, offset) per clip, from the clip index alone."""
    names = sorted(noises)
    plan = []
    for idx in range(n_clips):
        rng = np.random.default_rng([seed, idx])
        env = names[rng.integers(len(names))]
        offset = int(rng.integers(noises[env].numel() - CLIP_SAMPLES))
        plan.append((env, offset))
    return plan


class NoisyClips(Dataset):
    def __init__(self, base: ClipDataset, noises, plan, snr_db):
        self.base, self.noises, self.plan, self.snr = base, noises, plan, snr_db

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        clip, extra, label = self.base[idx]
        env, offset = self.plan[idx]
        noise = self.noises[env][offset:offset + CLIP_SAMPLES]
        return mix_at_snr(clip, noise, self.snr), extra, label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="run folder or glob")
    parser.add_argument("--split", default="test")
    parser.add_argument("--snr", type=float, nargs="+", default=[20, 10, 5, 0])
    parser.add_argument("--noise-dir", default="noise_test")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="first N clips (smoke tests)")
    args = parser.parse_args()

    device = get_device()
    run_dir = find_run_dir(args.run_dir)
    model, cfg, ckpt = load_run(run_dir, device)
    df = read_manifest(resolve_data_path(f"{args.split}_audio.csv"))
    if args.limit:
        df = df.head(args.limit)
    extra = None
    if ckpt["extra_dim"]:  # ASR features stay those of the clean audio
        asr_cfg = cfg["data"]["asr_features"]
        extra, _ = load_asr_features(df, resolve_data_path(asr_cfg["test"]), ckpt["asr_stats"])
    base = ClipDataset(df, extra_features=extra)
    noises = load_noises(resolve_data_path(args.noise_dir))
    plan = noise_plan(len(df), noises, args.seed)
    groups = (df["Show"].astype(str) + "/" + df["EpId"].astype(str)).to_numpy()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for snr in args.snr:
        loader = DataLoader(NoisyClips(base, noises, plan, snr), batch_size=16, shuffle=False,
                            num_workers=2)
        logits, labels = predict(model, loader, device, device.type == "cuda")
        probs = torch.softmax(logits, 1).numpy()
        y, pred = labels.numpy(), probs.argmax(1)
        out = df[KEY_COLUMNS].copy()
        out["label"], out["pred"], out["noise_env"] = y, pred, [e for e, _ in plan]
        for i, label in enumerate(LABELS):
            out[f"p_{label}"] = probs[:, i]
        tag = f"{args.split}_snr{snr:g}"
        out.to_csv(out_dir / f"predictions_{tag}.csv", index=False)
        metrics = classification_metrics(y, pred)
        metrics["macro_f1_ci95"] = bootstrap_ci(y, pred, macro_f1, groups=groups)
        metrics["snr_db"], metrics["noise"] = snr, sorted(noises)
        (out_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
        print(f"{run_dir.name} SNR {snr:g} dB: macro F1 {metrics['macro_f1']:.4f} "
              f"acc {metrics['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
