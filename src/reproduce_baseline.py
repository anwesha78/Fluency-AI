"""Reproduce the published frozen-HuBERT baseline end to end.

1. Train with the original, unmodified src/hubert_baseline.py.
2. Evaluate with the original src/evaluate_hubert.py on the full test set
   (2,441 clips) and on the recovered published subset (1,750 clips).
3. Convert the checkpoint into a stutter run folder ("baseline") and
   evaluate it with stutter.evaluate, which saves per-clip predictions and
   bootstrap CIs for the comparison tables.

    python src/reproduce_baseline.py --out outputs   [--skip-train]
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from config import DATA_DIR, PROJECT_ROOT
from stutter.common import load_config

SRC = PROJECT_ROOT / "src"
LEGACY_CKPT = DATA_DIR / "hubert_baseline.pt"


def run(*args, log=None):
    print("$", " ".join(map(str, args)), flush=True)
    out = subprocess.run([sys.executable, *map(str, args)], check=True, text=True,
                         capture_output=True)
    if log:
        Path(log).write_text(out.stdout + out.stderr)
    print(out.stdout[-2500:], flush=True)


def import_legacy(ckpt_path, run_dir):
    """Map the legacy HubertClassifier checkpoint onto SSLClassifier names."""
    legacy = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    head = {k.replace("classifier.", "head.", 1): v
            for k, v in legacy["model_state_dict"].items() if k.startswith("classifier.")}
    cfg = load_config(PROJECT_ROOT / "configs/legacy/hubert_baseline.yaml", ["name=baseline"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.save({"trainable_state": head, "config": cfg, "extra_dim": 0, "asr_stats": None,
                "labels": legacy["labels"], "encoder_revision": None,
                "legacy_val_loss": legacy["val_loss"],
                "legacy_val_accuracy": legacy["val_accuracy"]}, run_dir / "checkpoint.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    logs = out / "baseline_legacy_logs"
    logs.mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        run(SRC / "hubert_baseline.py", log=logs / "train.log")
    shutil.copy(LEGACY_CKPT, logs / "hubert_baseline.pt")
    for split in ["test", "test_1750"]:
        run(SRC / "evaluate_hubert.py", "--test-csv", DATA_DIR / f"{split}_audio.csv",
            "--checkpoint", LEGACY_CKPT, log=logs / f"evaluate_{split}.log")

    run_dir = out / "baseline"
    import_legacy(LEGACY_CKPT, run_dir)
    for split in ["test", "test_1750"]:
        run("-m", "stutter.evaluate", "--run-dir", run_dir, "--split", split)


if __name__ == "__main__":
    main()
