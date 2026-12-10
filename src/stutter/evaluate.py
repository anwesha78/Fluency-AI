"""Evaluate a trained run on a manifest (e.g. the held-out test split).

    python -m stutter.evaluate --run-dir outputs/<name> --split test
    python -m stutter.evaluate --run-dir outputs/<name> --split test_1750

Writes predictions_<split>.csv and metrics_<split>.json (with episode-level
bootstrap 95% CIs) into the run folder. Run this on the test split only for
configurations chosen on validation.
"""

import argparse
import glob
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from config import get_device
from stutter.common import build_model, load_asr_features, resolve_data_path
from stutter.data import KEY_COLUMNS, LABELS, ClipDataset, read_manifest
from stutter.metrics import bootstrap_ci, classification_metrics, macro_f1
from stutter.train import predict


def load_run(run_dir, device):
    ckpt = torch.load(Path(run_dir) / "checkpoint.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg, extra_dim=ckpt["extra_dim"])
    missing, unexpected = model.load_state_dict(ckpt["trainable_state"], strict=False)
    learned = {n for n, p in model.named_parameters() if p.requires_grad}
    if unexpected or learned & set(missing):
        raise RuntimeError(f"checkpoint mismatch: missing {sorted(learned & set(missing))[:5]}, "
                           f"unexpected {unexpected[:5]}")
    return model.to(device).eval(), cfg, ckpt


def find_run_dir(pattern):
    """A run folder, or a glob matching exactly one (e.g. on a mounted Kaggle input)."""
    if Path(pattern).is_dir():
        return Path(pattern)
    matches = [Path(p) for p in glob.glob(pattern, recursive=True) if Path(p).is_dir()]
    if len(matches) != 1:
        raise FileNotFoundError(f"{pattern}: {len(matches)} matching run folders")
    return matches[0]


def evaluate(run_dir, split, manifest=None, asr_csv=None, out_dir=None):
    out_dir = Path(out_dir or run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model, cfg, ckpt = load_run(run_dir, device)
    df = read_manifest(resolve_data_path(manifest or f"{split}_audio.csv"))

    extra = None
    if ckpt["extra_dim"]:
        asr_cfg = cfg["data"]["asr_features"]
        source = asr_csv or asr_cfg.get(split) or asr_cfg.get(split.split("_")[0])
        extra, _ = load_asr_features(df, resolve_data_path(source), ckpt["asr_stats"])

    loader = DataLoader(ClipDataset(df, extra_features=extra), batch_size=16, shuffle=False,
                        num_workers=0)
    amp = device.type == "cuda"
    logits, labels = predict(model, loader, device, amp)
    probs = torch.softmax(logits, 1).numpy()
    y, pred = labels.numpy(), probs.argmax(1)

    out = df[KEY_COLUMNS].copy()
    out["label"], out["pred"] = y, pred
    for i, label in enumerate(LABELS):
        out[f"p_{label}"] = probs[:, i]
    out.to_csv(out_dir / f"predictions_{split}.csv", index=False)

    metrics = classification_metrics(y, pred)
    groups = (df["Show"].astype(str) + "/" + df["EpId"].astype(str)).to_numpy()
    metrics["macro_f1_ci95"] = bootstrap_ci(y, pred, macro_f1, groups=groups)
    metrics["accuracy_ci95"] = bootstrap_ci(y, pred, lambda a, b: float((a == b).mean()),
                                            groups=groups)
    (out_dir / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--manifest", help="defaults to <split>_audio.csv")
    parser.add_argument("--asr-features", help="ASR feature CSV for fusion runs")
    parser.add_argument("--out-dir", help="where to write predictions/metrics (default: run dir)")
    args = parser.parse_args()
    m = evaluate(find_run_dir(args.run_dir), args.split, args.manifest, args.asr_features,
                 args.out_dir)
    lo, hi = m["macro_f1_ci95"]
    print(yaml.safe_dump({k: m[k] for k in ("n", "accuracy", "macro_f1", "weighted_f1")}))
    print(f"macro F1 95% CI (episode bootstrap): [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
